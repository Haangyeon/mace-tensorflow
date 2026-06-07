# Project Status — mace-tensorflow

**Repository:** https://github.com/Haangyeon/mace-tensorflow
**Current version:** v0.3-memory-aware-inference
**Date:** 2025-06

---

## Summary

mace-tensorflow is a faithful TensorFlow reproduction of the PyTorch MACE (Multi-Atomic Cluster Expansion) equivariant neural network potential. The project demonstrates that TensorFlow-native MACE with XLA compilation can achieve competitive inference speed and memory efficiency for atomistic simulations, while identifying clear remaining bottlenecks for large-scale force/stress computation.

---

## Completed Milestones

### v0.1 — Faithful Reproduction

- Full TensorFlow implementation of MACE architecture:
  - Spherical harmonics (up to l_max=3)
  - Bessel radial basis + polynomial cutoff
  - RealAgnosticResidualInteractionBlock (tensor product + symmetric contraction)
  - ResidualProduct (equivariant linear + gate + residual)
  - Atomic energy readout (linear + scatter sum)
- **Numerical alignment** verified against PyTorch MACE:
  - Energy error < 1e-8 per atom
  - Force error < 1e-5
  - Stress error < 1e-4
- Checkpoint conversion: PyTorch `.model` / `.pt` / `.npz` → TF weights
- SavedModel export with `predict_energy`, `predict_forces`, `predict_stress` signatures
- All 4 elements supported (H, C, N, O) with small checkpoint

### v0.2 — XLA Acceleration

- XLA-compiled inference via `tf.function(jit_compile=True)`
- Speed benchmark on WSL2 RTX 3060 Laptop:
  - XLA energy: **~10-20× faster** than TF eager
  - XLA energy_forces: **~5-10× faster** than TF eager
  - XLA speed approaches PyTorch (within 1.5-2× for energy, 1.2-1.5× for forces)
- Identified XLA autotuning failures at very large system sizes (~23K+ atoms)
- Stress computation not supported under XLA (unsupported ops in strain gradient)

### v0.3 — Memory-Aware Inference

- **Three forward paths** in `model.py`:
  - `inference_forward`: only energy/forces/stress, no intermediates
  - `train_forward`: energy + atomic_energies, no debug info
  - `debug_forward`: full intermediates (original behavior)
- **HEA-like memory scaling benchmark** with real FCC/BCC supercells:
  - Supercells: 4×4×4 to 12×12×12 (128–6912 atoms)
  - Backends: PyTorch, TF XLA, SavedModel
  - Dtypes: float64, float32
  - Modes: energy, energy_forces, energy_forces_stress
- **Key result: TF-XLA energy-only memory is lower than PyTorch at 6912 atoms**
- **Key result: TF-XLA energy+forces matches PyTorch at ≤4000 atoms**

---

## Optimization Attempts and Negative Results

All of the following were attempted and **failed** to enable FCC 6912 atoms energy_forces on a 6 GB GPU:

### 1. tf.recompute_grad — FAILED

- Wrapped `_inference_core` with `@tf.recompute_grad` to discard forward activations
- **Result: Increased memory by 7-12% under XLA**
- Reason: XLA already performs its own memory optimization (operator fusion, memory planning). `recompute_grad`'s semantics interfere with XLA's fusion strategy, causing less efficient compiled code.

### 2. Force chunking (eager mode) — FAILED

- Split force computation into chunks (1000/500/200 atoms), each with its own GradientTape
- **Result: Eager mode OOMs at 2048 atoms** — far worse than XLA
- Reason: Eager mode is ~3-5× less memory-efficient than XLA. Chunking doesn't help because each chunk still requires a full forward pass with GradientTape watching all positions.

### 3. Non-persistent GradientTape — NO EFFECT

- Changed `persistent=True` to `persistent=False` (force-only needs one gradient)
- **Result: No measurable memory change** — TF already optimizes single-use tapes.

### 4. Skip node_feats_list — MINOR

- When `use_last_readout_only=True`, only keep final layer's node_feats instead of list
- **Result: ~1-2% improvement** — not enough to fix 6912 atoms OOM.

### 5. Low-rank TP weights — FAILED (negative result)

- Factorized `tp_weights = radial_MLP(edge_feats)` into `a = MLP_A(edge_feats); tp_weights = a @ B`
- SVD initialization from teacher weights
- Tested ranks: 4, 8, 16, 32, full
- **Result: ALL ranks have IDENTICAL peak memory**
  - 2048 EF: 1.370 GB for all ranks
  - 4000 EF: 2.537-2.580 GB for all ranks
  - 6912 EF: OOM for all ranks
- **Reason: `a @ B` produces output `[n_edges, weight_numel]` — same shape as original.** Low-rank reduces parameter count but not runtime tensor size. The memory bottleneck is in GradientTape activation storage, not model parameters.

---

## Root Cause of Force Memory Bottleneck

The fundamental bottleneck is **TF GradientTape activation storage** during the backward pass:

1. **GradientTape must retain all intermediate activations** for computing `dE/dR`. This includes all 3 interaction layers' scatter/gather, tensor products, spherical harmonics intermediates.

2. **TF's GPU allocator enforces a hard VRAM limit** — it does not transparently overflow to system RAM on WSL2. PyTorch on WSL2 can use unified memory to exceed physical VRAM (e.g., 23.72 GB for 50K atoms).

3. **XLA optimizes the compiled graph** but cannot eliminate the need for activation storage during backward pass — this is a fundamental requirement of automatic differentiation.

4. **Parameter reduction (low-rank) does not help** because the bottleneck is intermediate tensor size, not weight size.

---

## Current Best Results

### Speed (WSL2 RTX 3060, small MACE, float64)

| Backend | 1000 atoms energy | 1000 atoms EF | 1000 atoms EFS |
|---------|------------------:|--------------:|---------------:|
| PyTorch | ~5 ms | ~15 ms | ~20 ms |
| TF eager | ~100 ms | ~300 ms | ~400 ms |
| TF XLA | ~3 ms | ~12 ms | N/A |
| SavedModel | ~50 ms | ~200 ms | ~300 ms |

### Memory — HEA FCC PBC (float64, peak allocated GB)

| Atoms | PyTorch E | XLA E | PyTorch EF | XLA EF |
|------:|----------:|------:|-----------:|-------:|
| 256 | 0.071 | 0.127 | 0.178 | 0.252 |
| 864 | 0.215 | 0.308 | 0.577 | 0.573 |
| 2048 | 0.494 | 0.542 | 1.334 | 1.368 |
| 4000 | 0.955 | 1.007 | 2.590 | 2.536 |
| 6912 | 1.642 | **1.533** | 4.466 | **OOM** |

### Maximum runnable system size (FCC, float64, 6 GB GPU)

| Mode | PyTorch | TF XLA |
|------|--------:|-------:|
| energy | 6912 (1.64 GB) | **6912** (1.53 GB) |
| energy_forces | **6912** (4.47 GB) | 4000 (2.54 GB) |
| energy_forces_stress | **6912** (4.47 GB) | N/A |

---

## Current Limitations

### 1. SavedModel not suitable for large systems

- Peak memory ~3-5× higher than XLA
- PBC energy correctness bug (E_err ~1.5-10)
- OOMs at ≥2048 atoms (float64)
- **Recommendation:** Use TF-XLA for inference, not SavedModel

### 2. XLA stress not supported

- XLA compilation fails for the stress path (unsupported ops in strain gradient computation)
- Only PyTorch and TF eager can compute stress
- **Workaround:** Use TF eager for stress (small systems only)

### 3. TF-XLA force large-system memory bottleneck

- TF-XLA energy_forces OOMs at FCC 6912 atoms (6 GB GPU)
- Root cause: GradientTape must retain all intermediate activations for backward pass
- TF's GPU allocator does not transparently overflow to system RAM on WSL2 (unlike PyTorch)
- **All Python-level optimization attempts have failed** (recompute, chunking, low-rank)

### 4. float32 requires retraining

- float32 halves memory but fails all correctness tests (E_err ~1e-2, F_err ~1e-3)
- The small MACE checkpoint was trained in float64; simply casting weights to float32 introduces unacceptable numerical errors
- **Requirement:** Retrain model in float32 or use mixed-precision calibration

### 5. Results only apply to small checkpoint

- All benchmarks use the small MACE checkpoint (4 elements, 8×0e+8×1o+8×2e, 3 layers)
- **Do not extrapolate** to MACE-OMAT, MACE-MP, or OMAT24 foundation models
- Foundation models have:
  - 10-100× more parameters
  - 2-4× more neighbors per atom
  - More layers and attention heads
  - Larger cutoffs
  - Always require force + stress

---

## Stopped Routes

The following approaches have been tried and confirmed ineffective for reducing force memory:

| Approach | Result | Reason |
|----------|--------|--------|
| `tf.recompute_grad` | +7-12% memory | Interferes with XLA fusion |
| Force chunking (eager) | OOM at 2048 | Eager mode far less efficient than XLA |
| Non-persistent GradientTape | No change | TF already optimizes single-use tapes |
| Skip node_feats_list | ~1-2% improvement | Not enough for 6912 atoms |
| **Low-rank TP weights** | **No memory change** | Output tensor shape unchanged; bottleneck is activations, not parameters |
| SavedModel large-system | OOM + correctness bug | Not viable for large PBC systems |
| float32 hard cast | Correctness fails | Needs retraining |

---

## Version History

| Version | Tag | Description |
|---------|-----|-------------|
| v0.1 | `v0.1.0` | Faithful TF MACE reproduction |
| v0.1.1 | `v0.1.1-benchmark-baseline` | WSL2 RTX 3060 benchmark baseline |
| v0.2 | `v0.2-xla-acceleration` | XLA-compiled energy/force inference |
| v0.3 | `v0.3-memory-aware-inference` | Memory-aware inference + HEA benchmark + negative results |

---

## Viable Next-Stage Directions

Python-level optimization has been exhausted. Further progress requires **systems-level work**:

### 1. Fused TensorProduct / SymmetricContraction kernel (most promising)

Custom CUDA/XLA kernel that avoids materializing the large intermediate tensor `[n_edges, mul1, mul2, 2L+1]` in the UVU tensor product. Currently this tensor is the single largest activation retained by GradientTape. A fused kernel could compute the weighted contraction directly without storing the full CG-contracted tensor.

### 2. Custom backward pass

Replace `tf.GradientTape` with a manually implemented `tf.custom_gradient` that computes `dE/dR` using only the necessary partial derivatives, avoiding storage of all intermediate activations.

### 3. TF unified memory on WSL2

Configure TensorFlow to use `cudaMallocManaged` or similar, allowing GPU memory to overflow to system RAM. This would give TF the same effective memory ceiling as PyTorch on WSL2.

### 4. Larger GPU

On a 12-24 GB GPU, TF-XLA would likely handle 6912 atoms easily (estimated ~5 GB needed).

---

## Documentation Index

| Document | Description |
|----------|-------------|
| [BENCHMARK_WSL2_RTX3060.md](BENCHMARK_WSL2_RTX3060.md) | v0.1 baseline benchmark (eager + SavedModel) |
| [BENCHMARK_XLA_WSL2_RTX3060.md](BENCHMARK_XLA_WSL2_RTX3060.md) | v0.2 XLA speed benchmark |
| [MEMORY_SCALING_HEA_WSL2_RTX3060.md](MEMORY_SCALING_HEA_WSL2_RTX3060.md) | v0.3 HEA memory scaling (inference_forward + dtype) |
| [FORCE_MEMORY_OPT_WSL2_RTX3060.md](FORCE_MEMORY_OPT_WSL2_RTX3060.md) | v0.3 force memory optimization attempts |
| [LOWRANK_TP_RESULTS.md](LOWRANK_TP_RESULTS.md) | v0.3 low-rank TP negative result |
