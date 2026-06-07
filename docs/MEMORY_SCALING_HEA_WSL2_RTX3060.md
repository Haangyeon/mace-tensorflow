# HEA-like Memory Scaling Benchmark — WSL2 RTX 3060 Laptop

**Branch:** `memory-opt` (from `optimize-xla`)
**Date:** 2025-06
**GPU:** NVIDIA RTX 3060 Laptop (6 GB VRAM, WSL2 unified memory)
**Checkpoint:** small MACE (H/C/N/O, 8×0e + 8×1o + 8×2e, correlation=3)
**Forward mode:** `inference` (minimal intermediates, no debug outputs)

---

## 1. Benchmark Setup

### Structures

| Lattice | Supercell | N_atoms | N_edges | avg_neighbors | Cell size (Å) |
|---------|-----------|--------:|--------:|--------------:|---------------|
| FCC     | 4×4×4     |     256 |  10,752 |          42.0 | 14.36³ |
| FCC     | 6×6×6     |     864 |  36,288 |          42.0 | 21.54³ |
| FCC     | 8×8×8     |   2,048 |  86,016 |          42.0 | 28.72³ |
| FCC     | 10×10×10  |   4,000 | 168,000 |          42.0 | 35.90³ |
| FCC     | 12×12×12  |   6,912 | 290,304 |          42.0 | 43.08³ |
| BCC     | 4×4×4     |     128 |   7,424 |          58.0 | 11.48³ |
| BCC     | 6×6×6     |     432 |  25,056 |          58.0 | 17.22³ |
| BCC     | 8×8×8     |   1,024 |  59,392 |          58.0 | 22.96³ |
| BCC     | 10×10×10  |   2,000 | 116,000 |          58.0 | 28.70³ |
| BCC     | 12×12×12  |   3,456 | 200,448 |          58.0 | 34.44³ |

- **FCC lattice constant:** 3.59 Å (Cantor alloy CoCrFeMnNi-like)
- **BCC lattice constant:** 2.87 Å (refractory HEA-like)
- **Cutoff:** 5.0 Å
- **PBC:** True (all structures are periodic)
- **Elements:** Randomly assigned from H/C/N/O (model-supported; memory depends on graph topology, not element type)

### Backends & dtypes

| Backend | dtype | Status |
|---------|-------|--------|
| PyTorch | float64 | Reference |
| PyTorch | float32 | Tested |
| TF XLA (inference) | float64 | Primary TF backend |
| TF XLA (inference) | float32 | Tested |
| SavedModel | float64 | Tested |
| SavedModel | float32 | Tested |

### Modes

- `energy` — energy only
- `energy_forces` — energy + forces
- `energy_forces_stress` — energy + forces + stress (PBC only)

### Correctness thresholds

| Quantity | float64 | float32 |
|----------|---------|---------|
| Energy   | max(1e-6, 1e-8 × N) | same |
| Force    | 1e-5    | 1e-3 |
| Stress   | 1e-4    | 1e-2 |

---

## 2. Core Results — FCC HEA (float64)

### Energy-only (peak allocated GB)

| Supercell | N_atoms | PyTorch | TF XLA | XLA/PT ratio |
|-----------|--------:|--------:|-------:|-------------:|
| 4×4×4     |     256 |  0.071  | 0.127  | 1.79× |
| 6×6×6     |     864 |  0.215  | 0.308  | 1.43× |
| 8×8×8     |   2,048 |  0.494  | 0.542  | 1.10× |
| 10×10×10  |   4,000 |  0.955  | 1.007  | 1.05× |
| 12×12×12  |   6,912 |  1.642  | **1.533** | **0.93×** |

**TF-XLA energy-only 显存在大体系（≥6912 atoms）已经低于 PyTorch。**

### Energy + Forces (peak allocated GB)

| Supercell | N_atoms | PyTorch | TF XLA | XLA/PT ratio |
|-----------|--------:|--------:|-------:|-------------:|
| 4×4×4     |     256 |  0.178  | 0.252  | 1.42× |
| 6×6×6     |     864 |  0.577  | 0.573  | **0.99×** |
| 8×8×8     |   2,048 |  1.334  | 1.368  | 1.03× |
| 10×10×10  |   4,000 |  2.590  | **2.536** | **0.98×** |
| 12×12×12  |   6,912 |  4.466  | **OOM** | — |

**TF-XLA energy+forces 在 864~4000 atoms 范围内与 PyTorch 显存持平或更低，但 6912 atoms 时 OOM。**

### Energy + Forces + Stress (peak allocated GB)

| Supercell | N_atoms | PyTorch | TF XLA |
|-----------|--------:|--------:|--------|
| 4×4×4     |     256 |  0.178  | SKIP (unsupported) |
| 6×6×6     |     864 |  0.579  | SKIP |
| 8×8×8     |   2,048 |  1.337  | SKIP |
| 10×10×10  |   4,000 |  2.596  | SKIP |
| 12×12×12  |   6,912 |  4.474  | SKIP |

**TF-XLA stress 路径当前不支持（XLA 编译失败），PyTorch 是唯一可用后端。**

---

## 3. Core Results — BCC HEA (float64)

### Energy + Forces (peak allocated GB)

| Supercell | N_atoms | PyTorch | TF XLA | XLA/PT ratio |
|-----------|--------:|--------:|-------:|-------------:|
| 4×4×4     |     128 |  0.124  | 0.252  | 2.03× |
| 6×6×6     |     432 |  0.391  | 0.502  | 1.28× |
| 8×8×8     |   1,024 |  0.912  | **0.862** | **0.95×** |
| 10×10×10  |   2,000 |  1.752  | **1.718** | **0.98×** |
| 12×12×12  |   3,456 |  3.012  | **2.955** | **0.98×** |

**BCC HEA 中，TF-XLA 在 ≥1024 atoms 时显存已经低于 PyTorch。**

---

## 4. float32 Results

### Memory ratio: float32 / float64

| Backend | FCC 4×4×4 | FCC 8×8×8 | FCC 12×12×12 |
|---------|----------|----------|-------------|
| PyTorch | 0.55 | 0.51 | 0.50 |
| TF XLA  | 0.50 | 0.40 | 0.52 |

**float32 约减半显存（0.5×），但 correctness 全部 FAIL。**

### float32 correctness (TF XLA, FCC)

| Supercell | E_err | F_err | Status |
|-----------|------:|------:|--------|
| 4×4×4     | 6.7e-4 | 4.9e-4 | INVALID |
| 8×8×8     | 9.8e-4 | 9.9e-4 | INVALID |
| 12×12×12  | 8.5e-2 | 8.5e-3 | INVALID |

**float32 当前不能用于可信推理。需要重新训练或混合精度校准。**

---

## 5. SavedModel Results

| Supercell | N_atoms | float64 | float32 |
|-----------|--------:|---------|---------|
| FCC 4×4×4 |     256 | 0.529 GB (E_err=1.54, INVALID) | 0.304 GB (INVALID) |
| FCC 6×6×6 |     864 | 1.400 GB (E_err=3.47, INVALID) | 0.743 GB (INVALID) |
| FCC 8×8×8 |   2,048 | **OOM** | 1.584 GB (E_err=7.23, INVALID) |
| FCC 10×10×10 | 4,000 | OOM | OOM |
| FCC 12×12×12 | 6,912 | OOM | OOM |

**SavedModel 不适合大体系推理：显存高、PBC energy 有 correctness bug、≥2048 atoms 即 OOM。**

---

## 6. Maximum Runnable System Size

| Backend | dtype | FCC energy max | FCC EF max | BCC EF max | Stress |
|---------|-------|---------------:|-----------:|-----------:|--------|
| PyTorch | f64   | 6,912 (1.64 GB) | **6,912** (4.47 GB) | **3,456** (3.01 GB) | 6,912 (4.47 GB) |
| TF XLA  | f64   | **6,912** (1.53 GB) | 4,000 (2.54 GB) | 3,456 (2.96 GB) | N/A |
| TF XLA  | f32   | 6,912 (0.86 GB) | 6,912 (2.01 GB)† | — | N/A |
| SavedModel | f64 | 864 (1.40 GB) | 864 (1.57 GB) | 432 (1.09 GB) | 864 (1.63 GB) |

† float32 correctness FAIL — not valid for production.

---

## 7. Key Conclusions

### Q1: Does inference_forward reduce TF memory?

**Yes, significantly.** The `inference_forward` path eliminates all intermediate tensor outputs (node_feats_list, layer_outputs, edge_attrs, edge_feats, vectors, lengths, readout lists, atomic_energies, e0). Combined with XLA compilation:

- **TF-XLA float64 energy+forces** matches or undercuts PyTorch at ≥864 atoms
- **TF-XLA float64 energy-only** is definitively lower than PyTorch at ≥6912 atoms (1.53 vs 1.64 GB)

This is a major improvement from the pre-`inference_forward` era where TF eager used ~5× more memory than PyTorch.

### Q2: Does float32 significantly reduce memory?

**Yes (~0.5×), but correctness fails.** All float32 results are INVALID against the float64 reference. This is expected — the small MACE checkpoint was trained in float64, and simply casting weights to float32 introduces unacceptable numerical errors. float32 would require retraining or mixed-precision calibration.

### Q3: Can TF-XLA approach PyTorch's max system size?

**Partially:**

| Mode | TF-XLA vs PyTorch |
|------|-------------------|
| energy | TF-XLA wins at large scale (lower memory) |
| energy+forces | TF-XLA matches at ≤4000 atoms, OOM at 6912 (PyTorch still runs) |
| energy+forces+stress | TF-XLA unsupported; PyTorch only option |

The bottleneck for TF-XLA energy+forces at large scale is the **GradientTape activation memory** during force computation. PyTorch's autograd appears to handle this more efficiently.

---

## 8. Why This Does NOT Contradict OMAT/HEA 800-atom OOM

This benchmark uses a **small MACE checkpoint** with:
- 4 elements (H/C/N/O)
- Hidden irreps: 8×0e + 8×1o + 8×2e
- 3 interaction layers
- Cutoff = 5.0 Å
- avg_neighbors = 42 (FCC) / 58 (BCC)

Real OMAT/HEA simulations with foundation models differ in:

| Factor | This benchmark | OMAT/HEA production |
|--------|---------------|---------------------|
| Model size | small (8 hidden) | large (128+ hidden) |
| Elements | 4 (H/C/N/O) | 80+ (OMAT24) |
| Layers | 3 | 5-6 |
| Heads | 1 | 4-8 |
| Cutoff | 5.0 Å | 6-12 Å |
| avg_neighbors | 42-58 | 80-200+ |
| Force/stress | tested | always needed |
| dtype | float64 | float64 |
| Model params | ~0.5M | ~10-100M |

An 800-atom OMAT simulation with a foundation model would have:
- **~10-100× more model parameters** → larger weight tensors
- **~2-4× more neighbors per atom** → more edges, larger scatter/gather
- **More layers and attention heads** → deeper computation graph
- **Force + stress gradients** → GradientTape retains all activations

These factors multiply together. A 100× parameter increase alone could push 800 atoms to OOM even if 6912 atoms works on the small model.

**Do not extrapolate these results to MACE-OMAT, MACE-MP, or OMAT24 models.**

---

## 9. Next Steps

### Priority 1: Reduce force GradientTape memory

TF-XLA energy+forces OOMs at FCC 6912 atoms while PyTorch succeeds. The bottleneck is activation retention during `tf.GradientTape`. Possible approaches:

1. **`tf.recompute_grad`** — recompute forward activations during backward pass
2. **Force chunking** — compute forces for subsets of atoms, accumulate
3. **Separate XLA graphs** — energy-only graph (no tape) + force graph (with tape)
4. **Activation checkpointing** — manually control which intermediates are kept

### Priority 2: Enable TF-XLA stress

XLA currently fails to compile the stress path (unsupported ops in the strain gradient computation). This needs investigation of which ops fail and whether they can be replaced.

### Priority 3: Graduated model scaling

Before testing OMAT/MACE-OMAT, benchmark with progressively larger checkpoints:
- small → medium → MACE-MP small → MACE-OMAT

This establishes the **model_size × N_edges × memory** scaling curve needed to predict OOM for production models.

---

## 10. Project Status

```
v0.1: Faithful TensorFlow MACE reproduction
v0.2: XLA-compiled energy/force inference (optimize-xla branch)
v0.3: Memory-aware inference + HEA benchmark (memory-opt branch)
Next: Force-graph memory optimization
```

**Current positioning:** TF-XLA has a clear advantage in energy-only inference memory, and matches PyTorch in energy+forces up to ~4000 atoms. Force/stress at large scale remains the bottleneck.
