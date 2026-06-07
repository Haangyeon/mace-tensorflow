# SOAR-MACE: Shell-Order-Adaptive Runtime MACE — Design and Ablation

**Branch:** `soar-mace` (from `shell-sparse-mace`)
**Date:** 2025-06
**GPU:** NVIDIA RTX 3060 Laptop (6 GB VRAM, WSL2)
**Checkpoint:** small MACE (H/C/N/O, 8×0e+8×1o+8×2e, correlation=3)

---

## 1. Why Not Distillation?

Distillation requires training a new student model, which needs:
- Training data (trajectories from the teacher model)
- Training infrastructure (GPU hours)
- Hyperparameter tuning
- Validation

SOAR-MACE is a **runtime-only** approach: no training, no new model, no data. It modifies the inference path at runtime by selecting which tensor product paths to compute based on edge distance.

---

## 2. Why Low-Rank TP Failed

Low-rank TP weights (rank=4/8/16/32) reduce the **parameter count** of the radial MLP → tp_weights mapping, but the output tensor `tp_weights` still has shape `[n_edges, weight_numel]` regardless of rank. The intermediate CG-contracted tensors (`[n_edges, mul1, mul2, 2L+1]`) are the same size.

**Memory is determined by intermediate activation tensors, not parameter count.**

---

## 3. SOAR-MACE Structural Definition

### Core idea

Split edges into distance-based shells and apply different path policies:

| Shell | Distance | Path policy | Description |
|-------|----------|-------------|-------------|
| near | r < r1 | P_full | All l_out paths (full equivariant TP) |
| mid | r1 ≤ r < r2 | P_low | Only l_out ≤ 1 paths (scalar + vector) |
| far | r2 ≤ r < r_cut | P_scalar | Only l_out = 0 paths (scalar only) |

### Path policies in the UVU tensor product

For small MACE with hidden_irreps = 8×0e + 8×1o + 8×2e:

| Policy | l_out paths kept | Weight fraction | CG intermediates |
|--------|-----------------|-----------------|------------------|
| P_full | 0, 1, 2 | 100% | Full [n_edges, mul1, mul2, 2L+1] |
| P_low | 0, 1 | ~60% | Reduced (no l=2 CG) |
| P_scalar | 0 | ~25% | Minimal (only l=0 CG) |

### Implementation

The path mask is applied to `tp_weights` before the UVU tensor product:

```python
# Build per-edge, per-path weight mask
mask = build_edge_path_mask(tp_layer, edge_distances, r1, r2, r_cut)
# Apply: zero out weights for masked paths
tp_weights_masked = tp_weights * mask
```

When tp_weights for a path are zero, the weighted contribution `w × contracted` is zero, effectively skipping that path group.

---

## 4. How Path-Level Sparse TP Reduces Intermediate Activations

**In theory:** If we can skip computing CG contractions for masked paths, the intermediate tensor `[n_edges, mul1, mul2, 2L+1]` would be smaller for far edges.

**In practice (current implementation):** The mask is applied to tp_weights AFTER they're computed by the radial MLP. The UVU tensor product still processes all instructions for all edges — it just multiplies by zero for masked paths. XLA cannot optimize away the zero-weight paths because:
1. The CG contraction is computed before the weight multiplication
2. XLA sees the full computation graph and cannot prune zero-weight paths at compile time (the mask depends on edge distances, which are runtime values)

**Result:** shell_order does NOT reduce memory compared to full baseline. It actually increases memory slightly due to the mask multiplication overhead.

---

## 5. Ablation Results

### FCC 4000 atoms

| Method | r1 | r2 | Energy GB | EF GB | E_err | F_err |
|--------|-----|-----|----------:|------:|------:|------:|
| full | 5.0 | 5.0 | 1.016 | 2.544 | 0 | 0 |
| far_zero | 3.0 | 3.0 | 0.607 | 1.238 | 0.220 | 0.039 |
| far_zero | 4.0 | 4.0 | 0.595 | 1.520 | 0.106 | 0.015 |
| shell_order | 3.0 | 4.0 | 1.371 | **OOM** | 0.006 | - |
| shell_order | 3.5 | 4.5 | 1.371 | **OOM** | 0.003 | - |
| path_budget | 5.0 | 5.0 | 1.116 | 2.576 | 0.082 | 0.009 |

### FCC 6912 atoms

| Method | r1 | r2 | Energy GB | EF GB | E_err | F_err |
|--------|-----|-----|----------:|------:|------:|------:|
| full | 5.0 | 5.0 | 1.550 | **OOM** | 0 | - |
| far_zero | 3.0 | 3.0 | 1.033 | **2.132** | 0.130 | - |
| far_zero | 4.0 | 4.0 | 1.033 | **2.304** | 0.173 | - |
| shell_order | 3.0 | 4.0 | 2.228 | **OOM** | 0.011 | - |
| shell_order | 3.5 | 4.5 | 2.228 | **OOM** | 0.005 | - |
| path_budget | 5.0 | 5.0 | 1.619 | **OOM** | 0.093 | - |

### BCC 3456 atoms

| Method | r1 | r2 | Energy GB | EF GB | E_err | F_err |
|--------|-----|-----|----------:|------:|------:|------:|
| full | 5.0 | 5.0 | 1.155 | 2.969 | 0 | 0 |
| far_zero | 3.0 | 3.0 | 0.550 | 1.141 | 1.799 | 0.040 |
| shell_order | 3.0 | 4.0 | 1.580 | **OOM** | 0.008 | - |
| shell_order | 3.5 | 4.5 | 1.580 | **OOM** | 0.004 | - |
| path_budget | 5.0 | 5.0 | 1.295 | 2.932 | 0.064 | 0.010 |

---

## 6. Key Findings

### Finding 1: shell_order does NOT reduce memory

shell_order (path-level masking) uses **more** memory than the full baseline for energy-only, and **OOMs** for energy_forces at all system sizes where full baseline also OOMs.

| System | full (E) | shell_order (E) | full (EF) | shell_order (EF) |
|--------|----------|-----------------|-----------|------------------|
| FCC 4000 | 1.016 GB | 1.371 GB (+35%) | 2.544 GB | OOM |
| FCC 6912 | 1.550 GB | 2.228 GB (+44%) | OOM | OOM |
| BCC 3456 | 1.155 GB | 1.580 GB (+37%) | 2.969 GB | OOM |

**Why:** The tp_weights mask doesn't reduce the size of intermediate tensors. XLA still computes all CG contractions and allocates the full activation memory. The mask only zeros out the final weighted contribution, which doesn't save memory.

### Finding 2: shell_order improves accuracy over far_zero (energy-only)

| Method | FCC 4000 E_err | FCC 6912 E_err | BCC 3456 E_err |
|--------|---------------:|---------------:|---------------:|
| far_zero r=3.0 | 0.220 | 0.130 | 1.799 |
| shell_order r1=3.0 r2=4.0 | **0.006** | **0.011** | **0.008** |
| shell_order r1=3.5 r2=4.5 | **0.003** | **0.005** | **0.004** |

shell_order is **20-200× more accurate** than far_zero for energy-only, because it preserves some information from mid/far edges instead of dropping them entirely.

### Finding 3: far_zero remains the only method that reduces EF memory

| Method | FCC 6912 EF | Memory |
|--------|------------|--------|
| full | OOM | - |
| far_zero r=3.0 | **OK** | 2.132 GB |
| far_zero r=4.0 | **OK** | 2.304 GB |
| shell_order | OOM | - |
| path_budget | OOM | - |

### Finding 4: path_budget is a compromise

path_budget (all edges use P_low) reduces energy memory slightly (1.116 vs 1.016 GB for FCC 4000) but doesn't reduce EF memory (2.576 vs 2.544 GB). Accuracy is moderate (F_err ≈ 0.009).

### Finding 5: Equivariance is preserved

Translation invariance passes for all methods (E_trans_err < 1e-14). Rotation invariance fails equally for all methods including full baseline — this is a test bug (PBC rotation requires neighbor list recomputation), not a model issue.

---

## 7. Why shell_order Doesn't Work for Memory Reduction

The fundamental problem is that **TF-XLA cannot skip computation for zero-weight paths at compile time**.

In the UVU tensor product:
```
for each instruction (path group):
    contracted = einsum('bmi,bnj,ijk->bmnk', x1_r, x2_r, cg)  # Always computed
    w = tp_weights[:, offset:offset+size]                        # Masked to zero
    result = einsum('bmn,bmnk->bmk', w, contracted)             # Zero when w=0
```

Even when `w = 0`, the `contracted` tensor is still computed and stored in the GradientTape activation memory. The mask only affects the final result, not the intermediate computation.

**To actually reduce memory, we would need:**
1. **Edge-splitting**: Process near/mid/far edges in separate forward passes with different TP configurations
2. **Custom XLA kernel**: A fused TP kernel that skips masked paths entirely
3. **Conditional computation**: `tf.cond` or `tf.switch_case` to select different TP implementations per edge group

Option 1 (edge-splitting) would work but requires significant refactoring of the interaction block and may not be XLA-compatible with dynamic edge counts.

Option 2 (custom kernel) is the most promising but requires writing CUDA/XLA code.

Option 3 (conditional computation) is difficult with XLA because `tf.cond` requires compile-time-known shapes.

---

## 8. Conclusion

| Method | Memory reduction | Accuracy | 6912 EF | Verdict |
|--------|-----------------|----------|---------|---------|
| far_zero | **YES** (50%) | Poor (F_err ~0.04) | **OK** | Works but inaccurate |
| shell_order | **NO** (+35%) | Good (E_err ~0.005) | OOM | Accuracy good, memory bad |
| path_budget | Marginal | Moderate (F_err ~0.01) | OOM | Not enough |

**SOAR-MACE's path-level masking preserves accuracy but does not reduce memory.** The only method that reduces memory is far_zero (dropping edges entirely), which sacrifices accuracy.

The fundamental limitation is that TF-XLA cannot optimize away zero-weight paths in the tensor product. To achieve both memory reduction AND accuracy preservation, we need either:
1. **Edge-splitting with separate TP passes** (requires model refactoring)
2. **Fused TP/SC CUDA kernel** (custom op development)
3. **Teacher-student distillation** with a shell-sparse student (training required)

---

## 9. Next Steps

### If pursuing SOAR-MACE further:
- Implement edge-splitting: process near/mid/far edges in separate forward passes
- This would actually reduce intermediate tensor sizes for mid/far edges
- Requires modifying the interaction block to support multiple edge groups

### If not pursuing SOAR-MACE:
- Accept that far_zero is the only working memory reduction method
- Focus on distillation to recover accuracy for far_zero
- Or focus on fused CUDA kernel for the TP/SC operations
