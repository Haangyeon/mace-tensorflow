# VALIDATION.md — MACE-TF Milestone Results

All milestones validated on TensorFlow 2.21.0, float64 precision.

## Milestone Summary

| Milestone | Content | Status | Max Error |
|---|---|---|---:|
| M1 | Irreps/SH/CG/Linear/TP/SC | PASS | 1.78e-15 |
| M2 | Radial pipeline (Bessel/Cutoff/FCNet) | PASS | 8.99e-08 |
| M3 | InteractionBlock + ProductBasisBlock | PASS | 1.98e-07 |
| M4 | Energy forward (full model) | PASS | 1.19e-07 |
| M5 | Forces (GradientTape) | PASS | 1.75e-08 |
| M6 | Stress/Virial (strain-based) | PASS | 2.94e-12 |
| M7 | SavedModel export | PASS | 5.55e-17 |
| M8 | MD stability (velocity Verlet) | PASS | E_drift ~1e-09 |
| M9 | Checkpoint conversion | PASS | 5.43e-08 |
| M10 | Real dataset inference | PASS | 9.17e-08 |
| M11 | Code freeze & engineering | PASS | N/A |

## Milestone 1: Equivariant Algebra Core

15/15 tests passed. All at machine precision.

| Test | Max Error |
|---|---:|
| small_corr2 | 1.11e-16 |
| small_corr3 | 2.22e-16 |
| med4_corr2 | 6.66e-16 |
| med4_corr3 | 4.44e-16 |
| med8_corr2 | 4.44e-16 |
| med8_corr3 | 8.88e-16 |
| med16_corr2 | 4.44e-16 |
| med16_corr3 | 1.05e-15 |
| med4_1o_corr2 | 4.44e-16 |
| med4_2e_corr2 | 4.44e-16 |
| med4_1o_corr3 | 6.66e-16 |
| med4_multi_corr2 | 6.66e-16 |
| med4_multi_corr3 | 8.88e-16 |
| med4_no_elem | 4.44e-16 |
| med4_large_batch | 1.78e-15 |

## Milestone 2: Radial Pipeline

6/6 tests passed. Errors from e3nn float32 CG limit.

| Module | Max Error | Notes |
|---|---:|---|
| BesselBasis | 8.88e-16 | Machine precision |
| PolynomialCutoff | 1.78e-15 | Machine precision |
| RadialEmbedding | 8.88e-16 | Machine precision |
| FullyConnectedNet | 1.27e-07 | e3nn float32 CG limit |
| tp_weights | 8.99e-08 | e3nn float32 CG limit |
| FC-TP message | 1.33e-15 | Machine precision |

## Milestone 3: InteractionBlock

9/9 tests passed.

| Level | Module | Max Error |
|---|---|---:|
| 1 | skip_tp | 2.42e-08 |
| 2 | linear_up | 2.22e-16 |
| 3 | conv_tp_weights | 1.68e-07 |
| 4 | conv_tp | 1.98e-07 |
| 5 | scatter_sum | 0.00e+00 |
| 6 | post_linear | 1.78e-15 |
| 7 | reshape_irreps | 0.00e+00 |
| 8 | InteractionBlock | 2.42e-08 |
| 9 | ProductBasisBlock | 1.11e-16 |

## Milestone 4: Energy Forward

4/4 tests passed.

| Case | Max Error |
|---|---:|
| case1_H2O | 6.67e-08 |
| case2_CH4 | 7.52e-08 |
| case3_random8 | 6.63e-08 |
| case4_random8_large | 1.19e-07 |

## Milestone 5: Forces

4/4 tests passed. Includes finite difference verification and rotation equivariance.

| System | E_err | F_err_max | FD_err(1e-5) | rot_F_err | Status |
|---|---:|---:|---:|---:|---|
| case1_H2O | 3.33e-08 | 1.75e-08 | 2.86e-10 | 4.58e-16 | PASS |
| case2_CH4 | 2.52e-08 | 9.22e-09 | 5.42e-11 | 4.26e-13 | PASS |
| case3_random8 | 1.21e-08 | 1.52e-09 | 2.08e-10 | 3.97e-14 | PASS |
| case4_random8_large | 2.06e-08 | 1.64e-08 | 2.98e-10 | 1.42e-13 | PASS |

## Milestone 6: Stress/Virial

2/2 tests passed. Includes finite difference strain verification.

| System | stress_err | virial_err | FD_strain_err | Status |
|---|---:|---:|---:|---|
| case1_periodic4 | 2.94e-12 | 6.36e-10 | 5.07e-10 | PASS |
| case2_periodic8 | 2.61e-11 | 5.65e-09 | 3.25e-09 | PASS |

## Milestone 7: SavedModel Export

ALL PASS. Energy/force/stress consistency at machine precision.

| Test | Result |
|---|---|
| case1_H2O (E/F) | PASS |
| case2_CH4 (E/F) | PASS |
| case3_random8 (E/F) | PASS |
| stress (SavedModel) | PASS |
| dynamic shape | PASS |

## Milestone 8: MD Stability

2/2 tests passed. 100-step velocity Verlet, energy conserved.

| System | NaN | Explosion | E_conserved | Steps | Status |
|---|---|---|---|---|---|
| case1_H2O | OK | OK | YES | 100 | PASS |
| case2_CH4 | OK | OK | YES | 100 | PASS |

## Milestone 9: Checkpoint Conversion

5/5 tests passed. Real PyTorch MACE checkpoint → TF weights.

| System | E_err | F_err_max | Stress_err | AE_err | Status |
|---|---:|---:|---:|---:|---|
| H2O | 5.93e-09 | 1.08e-08 | N/A | 1.82e-08 | PASS |
| CH4 | 1.02e-08 | 1.13e-08 | N/A | 5.22e-09 | PASS |
| crystal4 | 5.43e-08 | 6.20e-17 | 9.63e-09 | 2.35e-08 | PASS |
| random8 | 4.12e-08 | 1.36e-08 | N/A | 1.39e-08 | PASS |
| batch_H2O_CH4 | 1.02e-08 | 1.13e-08 | N/A | 1.82e-08 | PASS |

## Milestone 10: Real Dataset Inference

22/22 structures passed. 10 molecules + 10 crystals + 2 batches.

### PT/TF Alignment

| Dataset | N_structures | E_err_max | F_err_max | stress_err | Status |
|---|---:|---:|---:|---:|---|
| Non-periodic molecules | 10 | 2.62e-08 | 1.66e-08 | N/A | PASS |
| Periodic crystals | 10 | 9.17e-08 | 6.40e-08 | 4.58e-09 | PASS |
| Batch mixed systems | 2 | 3.81e-08 | 6.40e-08 | 1.43e-09 | PASS |

### SavedModel Consistency

| Dataset | N_structures | E_err_max | F_err_max | stress_err | Status |
|---|---:|---:|---:|---:|---|
| All structures | 22 | 1.78e-15 | 2.78e-16 | 2.49e-17 | PASS |

## Error Source Analysis

All errors above machine precision are attributable to:

1. **e3nn float32 CG coefficients**: PyTorch MACE uses e3nn which computes Clebsch-Gordan coefficients in float32, introducing ~1e-7 errors in tensor product and radial MLP stages.

2. **e3nn float32 radial MLP**: The `FullyConnectedTensorProduct` weight generation in e3nn uses float32 intermediates, contributing ~1e-7 errors.

These are inherent to the PyTorch MACE reference implementation, not to the TensorFlow port. The TF implementation itself achieves machine precision when compared against the same mathematical operations computed in float64.

## Benchmark Correctness Fix

### Bug

Initial WSL2 GPU benchmark showed E_err ~ 0.39 (100 atoms) and ~ 4.10 (500 atoms), contradicting Milestone 9/10 results.

### Root Cause

Benchmark script's PyTorch baseline used `gate=torch.nn.functional.silu`, but the checkpoint was generated with `gate=None`. The extra SiLU activation in every InteractionBlock caused completely wrong PyTorch outputs. TensorFlow was unaffected because `converter.py` reads config from JSON.

### Fix

1. All model hyperparameters now come from `checkpoint_config.json` (SINGLE SOURCE OF TRUTH)
2. Added `load_checkpoint_config()` and `print_and_assert_config()` to validate config
3. Added `test_benchmark_config_consistency.py` to catch future mismatches
4. Old benchmark results are VOID

### New Correctness Results

**Non-PBC** (energy/force only, stress = SKIP):

| case | N_atoms | total_E_err | E_err_per_atom | F_err | status |
|---|---:|---:|---:|---:|---|
| 100 atoms | 100 | 5.10e-07 | 5.10e-09 | 3.47e-08 | PASS |
| 500 atoms | 500 | 2.33e-06 | 4.67e-09 | 6.35e-08 | PASS |
| 1000 atoms | 1000 | 4.26e-06 | 4.26e-09 | 5.53e-08 | PASS |

**PBC** (energy/force/stress):

| case | N_atoms | total_E_err | E_err_per_atom | F_err | stress_err | status |
|---|---:|---:|---:|---:|---:|---|
| crystal4 (ref) | 4 | 5.43e-08 | 1.36e-08 | 8.93e-17 | 9.63e-09 | PASS |
| 100 atoms PBC | 100 | 4.48e-07 | 4.48e-09 | 5.24e-08 | 1.10e-10 | PASS |
| 500 atoms PBC | 500 | 2.29e-06 | 4.58e-09 | 1.10e-07 | 7.15e-11 | PASS |

Criteria: total_E_err < max(1e-6, 1e-8*N_atoms), F_err < 1e-5, stress_err < 1e-4 (PBC only)

### WSL2 Benchmark Summary

- PyTorch: fastest, lowest memory
- TF eager: ~10-20x slower than PyTorch
- SavedModel: ~2-4x faster than TF eager, ~3-6x slower than PyTorch
- All 45 cases PASS correctness
- No OOM at 100/500/1000 atoms

**NOTE**: Results apply only to the small MACE checkpoint (8x0e+8x1o+8x2e, correlation=3), float64, WSL2 RTX 3060 Laptop 6GB. Cannot be extrapolated to MACE-OMAT or production models.

See [docs/BENCHMARK_WSL2_RTX3060.md](../docs/BENCHMARK_WSL2_RTX3060.md) for full details.

## Validation Environment

- TensorFlow: 2.21.0
- Python: 3.x
- OS: Windows
- Precision: float64 throughout
- Date: 2026-06-06
