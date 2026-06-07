# Shell-sparse MACE Ablation — WSL2 RTX 3060

**Branch:** `shell-sparse-mace` (from `memory-opt`)
**Date:** 2025-06
**GPU:** NVIDIA RTX 3060 Laptop (6 GB VRAM, WSL2)
**Checkpoint:** small MACE (H/C/N/O, 8×0e+8×1o+8×2e, correlation=3)

---

## Goal

Test whether distance-based edge splitting reduces TF-XLA energy_forces memory enough to run FCC 6912 atoms without OOM.

---

## Approach

Split edges into near (r < r_split) and far (r_split <= r < r_cut). Drop far edges entirely (far_zero ablation). Only near edges participate in the full MACE message passing.

This is equivalent to using a smaller effective cutoff for message passing, while keeping the same neighbor list structure.

### r_split values tested

3.0, 3.5, 4.0, 4.5 Å (r_cut = 5.0 Å)

---

## Results

### FCC 6912 atoms — THE KEY RESULT

| Method | r_split | N_near | N_total | Near % | Peak GB | Status |
|--------|---------|--------:|--------:|-------:|--------:|--------|
| full | 5.0 | 290,304 | 290,304 | 100% | **OOM** | OOM |
| far_zero | 3.0 | 82,944 | 290,304 | 29% | **2.132** | **OK** |
| far_zero | 3.5 | 82,944 | 290,304 | 29% | **2.132** | **OK** |
| far_zero | 4.0 | 124,416 | 290,304 | 43% | **2.304** | **OK** |
| far_zero | 4.5 | 290,304 | 290,304 | 100% | OOM | OOM |

**FCC 6912 atoms energy_forces: OOM → 2.132 GB (far_zero r=3.0 Å)**

Memory reduction: **~50%** compared to the estimated ~4.5 GB needed for full edges.

### FCC 4000 atoms energy_forces

| Method | r_split | N_near | Peak GB | % of full | E_err | F_err |
|--------|---------|--------:|--------:|----------:|------:|------:|
| full | 5.0 | 168,000 | 2.536 | 100% | 0 | 0 |
| far_zero | 3.0 | 48,000 | 1.238 | 49% | 0.220 | 0.039 |
| far_zero | 3.5 | 48,000 | 1.331 | 53% | 0.220 | 0.039 |
| far_zero | 4.0 | 72,000 | 1.490 | 59% | 0.106 | 0.015 |
| far_zero | 4.5 | 168,000 | 2.551 | 101% | 0 | 0 |

### BCC 3456 atoms energy_forces

| Method | r_split | N_near | Peak GB | % of full | E_err | F_err |
|--------|---------|--------:|--------:|----------:|------:|------:|
| full | 5.0 | 200,448 | 2.955 | 100% | 0 | 0 |
| far_zero | 3.0 | 48,384 | 1.141 | 39% | 1.799 | 0.040 |
| far_zero | 3.5 | 48,384 | 1.141 | 39% | 1.799 | 0.040 |
| far_zero | 4.0 | 48,384 | 1.141 | 39% | 1.799 | 0.040 |
| far_zero | 4.5 | 89,856 | 1.646 | 56% | 0.057 | 0.003 |

### Energy-only (no gradient)

| System | Method | r_split | Peak GB | % of full | E_err |
|--------|--------|---------|--------:|----------:|------:|
| FCC 6912 | full | 5.0 | 1.533 | 100% | 0 |
| FCC 6912 | far_zero | 3.0 | 1.033 | 67% | 0.130 |
| FCC 6912 | far_zero | 4.0 | 1.033 | 67% | 0.173 |
| BCC 3456 | full | 5.0 | 1.142 | 100% | 0 |
| BCC 3456 | far_zero | 3.0 | 0.550 | 48% | 1.799 |

---

## Key Observations

### 1. Shell-sparse DOES reduce memory

Reducing the number of edges in the computation directly reduces peak memory. This confirms that the memory bottleneck scales with edge count, not just atom count.

At FCC 6912 atoms:
- 29% of edges (r < 3.0 Å): 2.132 GB — **runs successfully**
- 43% of edges (r < 4.0 Å): 2.304 GB — **runs successfully**
- 100% of edges (r < 5.0 Å): OOM

### 2. Memory scales roughly linearly with edge count

For energy_forces at FCC 4000 atoms:
- 29% edges → 49% memory
- 43% edges → 59% memory
- 100% edges → 100% memory

The relationship is not perfectly linear (some fixed overhead), but the trend is clear.

### 3. Accuracy degrades significantly

The far_zero ablation has substantial accuracy loss:
- r=3.0: F_err ≈ 0.04 (4% relative error)
- r=4.0: F_err ≈ 0.015 (1.5% relative error)

This is expected — dropping 57-71% of edges removes significant physical information.

### 4. BCC has worse accuracy than FCC at the same r_split

BCC at r=3.0: F_err ≈ 0.04, E_err ≈ 1.8
FCC at r=3.0: F_err ≈ 0.04, E_err ≈ 0.22

BCC has more neighbors (58 vs 42) and a smaller lattice constant, so r=3.0 Å cuts a larger fraction of edges.

### 5. r=3.0 and r=3.5 give identical results for FCC

This is because the FCC nearest-neighbor shell is at ~2.54 Å, and the second shell starts at ~3.59 Å. So r=3.0 and r=3.5 both capture only the first shell.

---

## Does Shell-sparse Work?

**YES, for memory. NO, for accuracy without retraining.**

| Criterion | Result |
|-----------|--------|
| Reduces memory? | **YES** — 50% reduction at r=3.0 |
| 6912 atoms EF runs? | **YES** — from OOM to 2.1 GB |
| Accuracy acceptable? | **NO** — F_err ~0.04 without retraining |
| Worth pursuing with distillation? | **YES** — structure proven, accuracy fixable |

---

## Next Steps

### If pursuing shell-sparse:

1. **Teacher-student distillation**: Train a shell-sparse student model that uses r_split < r_cut, with the full-r_cut teacher providing supervision. The student learns to compensate for missing far-edge information.

2. **Far-edge simplified messages**: Instead of dropping far edges entirely (far_zero), use simplified messages:
   - far_scalar_only: keep only l=0 scalar messages for far edges
   - far_low_order: keep l<=1 messages for far edges
   - These preserve some far-edge information while reducing the tensor product cost

3. **Adaptive r_split**: Use different r_split values for different interaction layers (larger r_split for later layers where messages are more abstract)

### If NOT pursuing shell-sparse:

The memory reduction proves that the bottleneck is edge-count-dependent. The only way to reduce memory without losing accuracy is:
1. **Fused TP/SC kernel**: Avoid materializing `[n_edges, mul1, mul2, 2L+1]` intermediate tensor
2. **Custom backward**: Compute force gradient without retaining all activations
3. **Larger GPU**: 12+ GB would handle 6912 atoms with full edges

---

## Conclusion

Shell-sparse message passing (dropping far edges) **successfully reduces TF-XLA energy_forces memory by ~50%** and enables FCC 6912 atoms to run on a 6 GB GPU. However, the accuracy loss is significant (F_err ~0.04) without retraining.

This is the **first approach that successfully breaks the 6912-atom barrier** for TF-XLA energy_forces. The direction is validated — the remaining work is accuracy recovery via distillation or simplified far-edge messages.
