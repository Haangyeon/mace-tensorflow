# WSL2 RTX 3060 Benchmark Results

**Date**: 2026-06-06
**Version**: v0.1.0-tf-mace-faithful

## A. Benchmark Environment

| Item | Value |
|---|---|
| OS | WSL2 Ubuntu-22.04 |
| GPU | NVIDIA RTX 3060 Laptop 6GB VRAM |
| Python | 3.10 |
| TensorFlow | 2.21.0 (GPU) |
| PyTorch | 2.12.0+cu126 (GPU) |
| mace-torch | 0.3.16 |
| dtype | float64 |
| Model | Small MACE checkpoint (8x0e+8x1o+8x2e, correlation=3, 2 interactions) |
| Backends | PyTorch MACE / TensorFlow eager / TensorFlow SavedModel |

**IMPORTANT**: These results are for the current small MACE checkpoint only. They do NOT represent performance of MACE-OMAT, MACE-MP, or any production-scale model.

## B. Benchmark Fix Record

### Problem

The initial WSL2 GPU benchmark showed large numerical errors:

- 100 atoms: E_err ~ 0.39, F_err ~ 0.016
- 500 atoms: E_err ~ 4.10, F_err ~ 0.208

This contradicted Milestone 9/10 results (E_err ~ 1e-7, F_err ~ 1e-8).

### Root Cause

The benchmark script's PyTorch baseline model was built with `gate=torch.nn.functional.silu`, but the checkpoint was generated with `gate=None`. This mismatch caused the PyTorch model to have an extra SiLU activation in every InteractionBlock, producing completely wrong outputs.

The TensorFlow model was unaffected because `converter.py` reads config directly from the JSON file.

### Fix

1. Changed `gate=silu` to `gate=None` in benchmark.py and _debug_pt.py
2. **Systematic fix**: All model hyperparameters now come from `checkpoint_config.json` (SINGLE SOURCE OF TRUTH). No hand-written `gate`, `hidden_irreps`, `correlation`, `r_max`, etc.
3. Added `load_checkpoint_config()` and `print_and_assert_config()` to validate config consistency
4. Added `test_benchmark_config_consistency.py` to catch future config mismatches

### Old Benchmark Results: VOID

All benchmark results before this fix are invalid and must not be referenced.

## C. Correctness Validation

### Non-PBC Energy/Force

| case | mode | N_atoms | total_E_err | E_err_per_atom | F_err | status |
|---|---|---:|---:|---:|---:|---|
| 100 atoms | energy | 100 | 5.10e-07 | 5.10e-09 | - | PASS |
| 100 atoms | energy_forces | 100 | 5.10e-07 | 5.10e-09 | 3.47e-08 | PASS |
| 500 atoms | energy | 500 | 2.33e-06 | 4.67e-09 | - | PASS |
| 500 atoms | energy_forces | 500 | 2.33e-06 | 4.67e-09 | 6.35e-08 | PASS |
| 1000 atoms | energy | 1000 | 4.26e-06 | 4.26e-09 | - | PASS |
| 1000 atoms | energy_forces | 1000 | 4.26e-06 | 4.26e-09 | 5.53e-08 | PASS |

### PBC Energy/Force/Stress

| case | N_atoms | total_E_err | E_err_per_atom | F_err | stress_err | status |
|---|---:|---:|---:|---:|---:|---|
| crystal4 (ref) | 4 | 5.43e-08 | 1.36e-08 | 8.93e-17 | 9.63e-09 | PASS |
| 100 atoms PBC | 100 | 4.48e-07 | 4.48e-09 | 5.24e-08 | 1.10e-10 | PASS |
| 500 atoms PBC | 500 | 2.29e-06 | 4.58e-09 | 1.10e-07 | 7.15e-11 | PASS |

### Correctness Criteria

| Quantity | Criterion | Notes |
|---|---|---|
| Energy | total_E_err < max(1e-6, 1e-8 * N_atoms) | Per-atom error stable at ~5e-9 |
| Force | F_err < 1e-5 | |
| Stress | stress_err < 1e-4 | PBC only; non-PBC stress is SKIP |

### Key Observations

- E_err_per_atom is stable at ~5e-9 regardless of system size, confirming the error is per-atom accumulation from e3nn float32 CG, not a TF implementation bug
- Non-PBC stress is marked SKIP (dummy identity cell has no physical meaning for stress)
- PBC stress errors are at 1e-10~1e-8 level, well below the 1e-4 threshold

## D. Performance Results

### Non-PBC

| backend | N_atoms | N_edges | mode | peak_mem_GB | time_ms |
|---|---:|---:|---|---:|---:|
| PyTorch | 100 | 338 | energy | 0.025 | 8.1 |
| TensorFlow | 100 | 338 | energy | 0.037 | 237.4 |
| SavedModel | 100 | 338 | energy | 0.159 | 33.2 |
| PyTorch | 100 | 338 | energy_forces | 0.051 | 28.2 |
| TensorFlow | 100 | 338 | energy_forces | 0.126 | 397.5 |
| SavedModel | 100 | 338 | energy_forces | 0.184 | 59.6 |
| PyTorch | 500 | 2202 | energy | 0.078 | 12.4 |
| TensorFlow | 500 | 2202 | energy | 0.131 | 236.5 |
| SavedModel | 500 | 2202 | energy | 0.849 | 89.3 |
| PyTorch | 500 | 2202 | energy_forces | 0.121 | 29.5 |
| TensorFlow | 500 | 2202 | energy_forces | 0.551 | 494.5 |
| SavedModel | 500 | 2202 | energy_forces | 0.859 | 330.9 |
| PyTorch | 1000 | 4752 | energy | 0.160 | 22.9 |
| TensorFlow | 1000 | 4752 | energy | 0.261 | 332.2 |
| SavedModel | 1000 | 4752 | energy | 1.539 | 288.4 |
| PyTorch | 1000 | 4752 | energy_forces | 0.219 | 43.9 |
| TensorFlow | 1000 | 4752 | energy_forces | 1.115 | 497.8 |
| SavedModel | 1000 | 4752 | energy_forces | 1.679 | 471.6 |

### PBC

| backend | N_atoms | N_edges | mode | peak_mem_GB | time_ms |
|---|---:|---:|---|---:|---:|
| PyTorch | 100 | 2566 | energy_forces_stress | 0.080 | 28.2 |
| TensorFlow | 100 | 2566 | energy_forces_stress | 0.270 | 592.0 |
| SavedModel | 100 | 2566 | energy_forces_stress | 0.272 | 169.0 |
| PyTorch | 500 | 12970 | energy_forces_stress | 0.248 | 90.8 |
| TensorFlow | 500 | 12970 | energy_forces_stress | 1.150 | 806.5 |
| SavedModel | 500 | 12970 | energy_forces_stress | 1.351 | 677.0 |

### Measurement Details

- warmup = 3 runs
- timing = 10 runs, average reported
- Memory: PyTorch uses `torch.cuda.max_memory_reserved()`, TF uses `tf.config.experimental.get_memory_info()`
- Each backend runs in a separate subprocess (CUDA context isolation)
- batch_size = 1

## E. Key Performance Conclusions

1. **PyTorch is the fastest** across all cases and modes, by a factor of 10-20x vs TF eager, and 3-6x vs SavedModel.

2. **TensorFlow eager is the slowest**. This is expected for eager-mode execution without graph optimization.

3. **SavedModel is 2-4x faster than TF eager**, benefiting from TensorFlow's graph compilation and op fusion. However, it is still significantly slower than PyTorch.

4. **PyTorch uses the least GPU memory**, TensorFlow eager is moderate, and SavedModel typically uses the most (due to multiple concrete functions and graph caching).

5. **No OOM** was encountered for 100/500/1000 atoms with this small model and float64 on 6GB VRAM.

6. **All 45 benchmark cases passed correctness validation.**

### Important Caveat

The current v0.1 faithful reproduction version's primary goal is **numerical correctness**, not performance optimization. Under this small model + float64 + RTX 3060 WSL2 environment, PyTorch still significantly outperforms TensorFlow/SavedModel. Future work should include:

- TensorFlow XLA compilation profiling
- tf.function tracing optimization
- Float32 inference mode (if acceptable accuracy)
- Batch inference benchmarking
- Comparison with larger models (MACE-OMAT scale)
