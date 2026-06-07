# Low-rank TP Results — WSL2 RTX 3060

**Branch:** `lowrank-tp` (from `force-memory-opt`)
**Date:** 2025-06
**GPU:** NVIDIA RTX 3060 Laptop (6 GB VRAM, WSL2)
**Checkpoint:** small MACE (H/C/N/O, 8×0e + 8×1o + 8×2e, correlation=3)

---

## Goal

Reduce TF-XLA `energy_forces` GPU memory via low-rank tensor-product weights, enabling FCC 6912 atoms without OOM.

---

## Approach

### Low-rank factorization

Original:
```
tp_weights = radial_MLP(edge_feats)    # [n_edges, weight_numel]
```

Low-rank:
```
a = radial_MLP_A(edge_feats)           # [n_edges, rank]
tp_weights = a @ B                      # [n_edges, weight_numel]
```

Where `B` is a trainable `[rank, weight_numel]` matrix.

### SVD initialization

Teacher weights (full-rank radial MLP last layer) are factorized via SVD:
```
W = U @ diag(S) @ Vt
student_last_layer = U[:, :rank] * S[:rank]   # [h, rank]
B = Vt[:rank, :]                                # [rank, weight_numel]
```

This gives the best rank-r approximation of the teacher's tp_weights.

### Ranks tested

4, 8, 16, 32, full (= weight_numel ≈ 64)

---

## Results

### Memory (peak allocated GB) — ALL RANKS IDENTICAL

| System | Mode | rank=4 | rank=8 | rank=16 | rank=32 | rank=full |
|--------|------|-------:|-------:|--------:|--------:|----------:|
| 2048 E | energy | 0.544 | 0.544 | 0.544 | 0.544 | 0.544 |
| 2048 EF | EF | 1.370 | 1.370 | 1.370 | 1.370 | 1.370 |
| 4000 E | energy | 1.008 | 1.008 | 1.008 | 1.008 | 1.008 |
| 4000 EF | EF | 2.580 | 2.580 | 2.580 | 2.537 | 2.537 |
| 6912 E | energy | 1.535 | 1.535 | 1.535 | 1.535 | 1.535 |
| 6912 EF | EF | **OOM** | **OOM** | **OOM** | **OOM** | **OOM** |

### Correctness (vs full-rank teacher)

| Rank | 2048 E_err | 2048 F_err | 4000 E_err | 4000 F_err |
|------|-----------:|-----------:|-----------:|-----------:|
| 4 | 8.67 | 0.24 | 15.5 | 0.27 |
| 8 | 0.097 | 0.24 | 1.55 | 0.25 |
| 16 | 11.1 | 0.13 | 22.8 | 0.15 |
| 32 | 18.0 | 0.034 | 35.6 | 0.037 |
| full | 0 | 0 | 0 | 0 |

Note: E_err is absolute (not per-atom), so it grows with system size. SVD initialization alone is insufficient — distillation training would be needed.

---

## Conclusion

**Low-rank TP weights do NOT reduce GPU memory.**

### Why?

The low-rank factorization `a @ B` produces an output tensor of the **same shape** `[n_edges, weight_numel]` as the original. The memory savings from smaller MLP weights are negligible compared to the runtime tensor allocations:

1. **Model parameters**: ~0.01 GB (negligible regardless of rank)
2. **tp_weights tensor**: `[n_edges, weight_numel]` — same size for all ranks
3. **GradientTape activations**: dominates at large scale — depends on computation graph structure, not parameter count

The GPU memory bottleneck is in the **intermediate activations retained by GradientTape** during the backward pass, not in the model parameters or the tp_weights tensor itself.

### What would actually reduce memory?

Approaches that could work (not yet attempted):

1. **Fused TP kernel**: Replace the UVU einsum with a custom op that avoids materializing the full `[n_edges, mul1, mul2, 2L+1]` CG-contracted tensor
2. **Custom backward**: Manually implement the force gradient without retaining all activations
3. **TF unified memory**: Enable TF to use system RAM overflow on WSL2
4. **Larger GPU**: The estimated ~5 GB needed for 6912 atoms EF would fit on a 12+ GB GPU

---

## Verdict

**FCC 6912 atoms energy_forces on TF-XLA with low-rank TP: NOT ACHIEVED.**

Low-rank TP weights reduce parameter count but not runtime memory. The approach does not address the actual bottleneck (GradientTape activation storage). Distillation training would improve correctness but would not help with memory.
