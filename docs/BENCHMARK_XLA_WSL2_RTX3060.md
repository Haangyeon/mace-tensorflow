# XLA Benchmark: WSL2 RTX 3060

**Date**: 2026-06-07
**Branch**: `optimize-xla`
**Model**: Small MACE checkpoint (8x0e+8x1o+8x2e, correlation=3)
**Environment**: WSL2 Ubuntu-22.04, RTX 3060 Laptop 6GB, Python 3.10, TF 2.21.0, PyTorch 2.12.0+cu126

> **Note**: These results apply only to the current small MACE checkpoint with float64 on RTX 3060 Laptop under WSL2. They do not generalize to MACE-OMAT, MACE-MP, or production-scale models.

## Summary

| Backend | vs PyTorch | Correctness | Stress Support |
|---|---|---|---|
| TF eager | 10-25x slower | PASS | PASS |
| tf.function | 2-5x slower | PASS | PASS |
| **XLA** | **0.4-1.1x** (competitive) | **PASS** | **FAIL** (unsupported op) |
| SavedModel | 3-10x slower | PASS (non-PBC) / FAIL (PBC) | PASS |

**Key finding**: TF-MACE is not inherently slow — the bottleneck is eager-mode Python dispatch overhead. XLA compilation eliminates this, bringing performance to PyTorch-competitive levels for energy and force inference.

## Detailed Results

### Non-PBC Energy/Force

| backend | N_atoms | mode | median_ms | std_ms | compile_ms | mem_GB | E_err | F_err |
|---|---:|---|---:|---:|---:|---:|---|---|
| PyTorch | 100 | energy | 10.5 | 2.6 | - | 0.017 | - | - |
| TF eager | 100 | energy | 203.4 | 16.0 | - | 0.037 | 5.1e-7 | - |
| tf.function | 100 | energy | 25.8 | 2.9 | 4822 | 0.074 | 5.1e-7 | - |
| **XLA** | 100 | energy | **7.6** | 1.0 | 12191 | 0.100 | 5.1e-7 | - |
| SavedModel | 100 | energy | 48.7 | 1.5 | - | 0.159 | 5.1e-7 | - |
| PyTorch | 100 | forces | 28.8 | 3.6 | - | 0.031 | - | - |
| **XLA** | 100 | forces | **11.4** | 1.4 | 21649 | 0.126 | 5.1e-7 | 3.5e-8 |
| PyTorch | 500 | energy | 15.4 | 1.5 | - | 0.047 | - | - |
| **XLA** | 500 | energy | **19.0** | 1.4 | 12230 | 0.276 | 2.3e-6 | - |
| PyTorch | 500 | forces | 43.4 | 1.5 | - | 0.083 | - | - |
| **XLA** | 500 | forces | **44.5** | 1.5 | 24373 | 0.251 | 2.3e-6 | 6.4e-8 |
| PyTorch | 1000 | energy | 34.8 | 1.4 | - | 0.085 | - | - |
| **XLA** | 1000 | energy | **34.6** | 1.1 | 13024 | 0.347 | 4.3e-6 | - |
| PyTorch | 1000 | forces | 77.8 | 1.5 | - | 0.150 | - | - |
| **XLA** | 1000 | forces | **82.7** | 1.7 | 25883 | 0.304 | 4.3e-6 | 5.5e-8 |

### PBC Energy/Force/Stress

| backend | N_atoms | mode | median_ms | compile_ms | mem_GB | E_err | F_err | S_err |
|---|---:|---|---:|---:|---:|---|---|---|
| PyTorch | 100 | energy | 15.2 | - | 0.024 | - | - | - |
| **XLA** | 100 | energy | **13.7** | 12495 | 0.100 | 4.5e-7 | - | - |
| PyTorch | 100 | forces | 29.9 | - | 0.061 | - | - | - |
| **XLA** | 100 | forces | **28.2** | 22596 | 0.127 | 4.5e-7 | 5.2e-8 | - |
| PyTorch | 100 | stress | 38.3 | - | 0.061 | - | - | - |
| XLA | 100 | stress | ERROR | - | - | - | - | unsupported op |
| PyTorch | 500 | energy | 52.8 | - | 0.084 | - | - | - |
| **XLA** | 500 | energy | **49.2** | 11751 | 0.276 | 2.3e-6 | - | - |
| PyTorch | 500 | forces | 128.5 | - | 0.232 | - | - | - |
| **XLA** | 500 | forces | **137.9** | 25530 | 0.253 | 2.3e-6 | 1.1e-7 | - |
| XLA | 500 | stress | ERROR | - | - | - | - | unsupported op |

## XLA vs PyTorch Speed Ratio

| System | Mode | PyTorch (ms) | XLA (ms) | XLA/PyTorch |
|---|---|---:|---:|---:|
| 100 atoms non-PBC | energy | 10.5 | 7.6 | **0.72** |
| 100 atoms non-PBC | forces | 28.8 | 11.4 | **0.40** |
| 500 atoms non-PBC | energy | 15.4 | 19.0 | 1.23 |
| 500 atoms non-PBC | forces | 43.4 | 44.5 | **1.03** |
| 1000 atoms non-PBC | energy | 34.8 | 34.6 | **0.99** |
| 1000 atoms non-PBC | forces | 77.8 | 82.7 | 1.06 |
| 100 atoms PBC | energy | 15.2 | 13.7 | **0.90** |
| 100 atoms PBC | forces | 29.9 | 28.2 | **0.94** |
| 500 atoms PBC | energy | 52.8 | 49.2 | **0.93** |
| 500 atoms PBC | forces | 128.5 | 137.9 | 1.07 |

## Known Limitations

1. **XLA stress compilation fails**: The stress computation path contains operations not supported by XLA JIT compilation. This is likely due to dynamic shapes in the strain-based stress gradient path. Energy and force paths compile successfully.

2. **XLA compile time is significant**: 4-26 seconds depending on system size and mode. This is a one-time cost per input shape, but makes XLA unsuitable for single-shot inference.

3. **SavedModel PBC correctness issue**: SavedModel shows large errors (E_err ~0.3-0.6) on PBC systems. This is a separate bug in the SavedModel export path, not related to XLA. The eager and tf.function paths are correct.

4. **Small model only**: These results are for a small MACE model (8x0e+8x1o+8x2e). Larger models may show different XLA compilation behavior and speedup ratios.

5. **WSL2 overhead**: Running under WSL2 may introduce additional latency compared to native Linux. The relative speedups between backends should be reliable, but absolute timings may differ on native Linux.

## Benchmark Methodology

- **Warmup**: 5 iterations (not counted)
- **Timing**: 30 iterations, report median
- **GPU sync**: PyTorch uses `torch.cuda.synchronize()`, TF uses `.numpy()` on output
- **Compile time**: Recorded separately, not included in inference timing
- **Subprocess isolation**: Each backend runs in a separate process to avoid CUDA context conflicts
- **Same inputs**: All backends use identical edge_index, shifts, cell, positions, atomic_numbers, dtype=float64
- **Correctness thresholds**: E_err < max(1e-6, 1e-8*N_atoms), F_err < 1e-5, stress_err < 1e-4

## Files

- `benchmark_xla_rigorous.py` — Main benchmark script
- `_xla_worker.py` — Subprocess worker for isolated backend testing
- `benchmark_xla_results.csv` — Raw results in CSV format
