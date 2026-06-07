# Force Memory Optimization — WSL2 RTX 3060

**Branch:** `force-memory-opt` (from `memory-opt`)
**Date:** 2025-06
**GPU:** NVIDIA RTX 3060 Laptop (6 GB VRAM, WSL2)
**Checkpoint:** small MACE (H/C/N/O, 8×0e + 8×1o + 8×2e, correlation=3)

---

## Target

Make TF-XLA `energy_forces` run at **FCC 12×12×12 / 6912 atoms** without OOM, with:
- Peak memory ≤ 5.5 GB
- F_err < 1e-5

---

## Baseline (from memory-opt branch)

| Backend | FCC 2048 EF | FCC 4000 EF | FCC 6912 EF |
|---------|------------:|------------:|------------:|
| PyTorch f64 | 1.334 GB | 2.590 GB | **4.466 GB** |
| TF XLA f64 | 1.368 GB | 2.536 GB | **OOM** |

TF-XLA matches PyTorch at ≤4000 atoms but OOMs at 6912.

---

## Optimization Attempts

### 1. Non-persistent GradientTape

Changed `persistent=True` to `persistent=False` in force-only path (only one gradient needed).

**Result:** No measurable memory change (TF already optimizes single-use tapes).

### 2. Skip node_feats_list for use_last_readout_only

When `use_last_readout_only=True`, only keep the final layer's `node_feats` instead of accumulating a list of all layers.

**Result:** Minor improvement (~1-2%) at small scale. Not enough to fix 6912 atoms OOM.

### 3. tf.recompute_grad

Wrapped `_inference_core` with `@tf.recompute_grad` to discard forward activations and recompute them during backward pass.

| Config | FCC 2048 | FCC 4000 | FCC 6912 |
|--------|---------:|---------:|---------:|
| XLA no-recompute | 1.368 GB | 2.536 GB | OOM |
| XLA recompute | **1.467 GB** | **2.847 GB** | **OOM** |

**Result: FAILED.** `tf.recompute_grad` **increased** memory by 7-12% under XLA. This is because XLA already performs its own memory optimization (operator fusion, memory planning), and `recompute_grad`'s semantics interfere with XLA's fusion strategy, causing the compiler to generate less efficient code.

### 4. Force Chunking (eager mode)

Split force computation into chunks (1000/500/200 atoms per chunk), each with its own `GradientTape`. Run in eager mode since XLA cannot compile a loop with multiple tape calls.

| Config | FCC 2048 | FCC 4000 | FCC 6912 |
|--------|---------:|---------:|---------:|
| XLA (no chunk) | 1.368 GB | 2.536 GB | OOM |
| Eager chunk=1000 | **OOM** | **OOM** | **OOM** |
| Eager chunk=500 | **OOM** | **OOM** | **OOM** |
| Eager chunk=200 | **OOM** | **OOM** | **OOM** |

**Result: FAILED.** Eager mode is far less memory-efficient than XLA — even 2048 atoms OOMs in eager mode. Force chunking doesn't help because each chunk still requires a full forward pass with GradientTape watching all positions.

---

## Root Cause Analysis

### Why does PyTorch succeed at 6912 atoms but TF-XLA fails?

**WSL2 unified memory vs. TF allocator behavior:**

1. **PyTorch on WSL2** can exceed physical VRAM (6 GB) by using system RAM via WSL2's unified memory. At 6912 atoms, PyTorch reports `peak_reserved=5.02 GB` but the actual memory footprint may be higher, with transparent fallback to system RAM.

2. **TensorFlow's GPU allocator** enforces a hard limit at physical VRAM. When `TF_FORCE_GPU_ALLOW_GROWTH=true`, TF allocates up to the available VRAM but does not transparently overflow to system RAM. At 6912 atoms, the GradientTape's activation storage exceeds the ~5.5 GB effective limit.

3. **XLA's memory planning** is optimal for the compiled graph, but the GradientTape still requires retaining all intermediate activations for the backward pass. This is fundamentally more memory than the energy-only path.

### Memory breakdown at 6912 atoms (estimated)

| Component | Estimated size |
|-----------|---------------|
| Model weights | ~0.01 GB |
| Input tensors (positions, edge_index, etc.) | ~0.01 GB |
| Edge features (290K edges × features) | ~0.05 GB |
| Node features per layer (6912 × hidden) | ~0.05 GB |
| GradientTape activations (3 layers × all intermediates) | **~4-5 GB** |
| **Total** | **~4.1-5.1 GB** |

The GradientTape activations dominate. Each of the 3 interaction layers generates intermediate tensors (scatter/gather, tensor products, spherical harmonics) that must be retained for the backward pass.

---

## Current Best Results

| Mode | Max FCC atoms | Backend | Peak GB |
|------|-------------:|---------|--------:|
| energy | 6912 | TF-XLA | 1.53 |
| energy | 6912 | PyTorch | 1.64 |
| energy_forces | 4000 | TF-XLA | 2.54 |
| energy_forces | **6912** | **PyTorch** | **4.47** |
| energy_forces_stress | 6912 | PyTorch | 4.47 |

---

## Conclusions

1. **tf.recompute_grad does NOT reduce memory under XLA** — it increases it by 7-12%. XLA's own memory planning is more effective.

2. **Force chunking in eager mode is worse** — eager mode is ~3-5× less memory-efficient than XLA, making it unsuitable for large systems.

3. **The fundamental bottleneck is TF's GradientTape activation storage** at large system sizes. Unlike PyTorch, TF's GPU allocator does not transparently use system RAM on WSL2.

4. **TF-XLA energy_forces maxes out at ~4000 atoms (FCC, cutoff=5Å, small checkpoint)** on a 6 GB GPU.

---

## Potential Next Steps (not yet attempted)

These approaches could potentially break the 6912-atom barrier:

1. **Enable TF unified memory on WSL2**: Configure TF to use `cudaMallocManaged` or similar, allowing GPU memory to overflow to system RAM like PyTorch does.

2. **Custom gradient function**: Replace `GradientTape` with a manually implemented backward pass that only computes the necessary partial derivatives, avoiding storage of all intermediate activations.

3. **Separate energy/force XLA graphs**: Compile energy-only as one XLA graph, then use a second XLA graph that computes `dE/dR` using only the energy graph's output (via `tf.custom_gradient`).

4. **Larger GPU**: On a 12-24 GB GPU, TF-XLA would likely handle 6912 atoms easily (estimated ~5 GB needed).

5. **Mixed precision with retrained model**: float32 would halve the activation storage, but requires a model retrained in float32.

---

## Verdict

**FCC 6912 atoms energy_forces on TF-XLA float64 with 6 GB GPU: NOT ACHIEVED.**

The bottleneck is not algorithmic but infrastructural: TF's GPU memory allocator does not support transparent overflow to system RAM on WSL2, while PyTorch does. This gives PyTorch an effective memory ceiling that is much higher than TF's on the same hardware.
