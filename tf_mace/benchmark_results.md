# MACE Benchmark Results

**All model hyperparams from checkpoint_config.json (single source of truth)**

- Checkpoint: small MACE (8x0e+8x1o+8x2e, correlation=3)
- dtype: float64
- GPU: WSL2 RTX 3060 Laptop 6GB
- warmup=3, repeat=10
- Energy threshold: total_E_err < max(1e-6, 1e-8 * N_atoms)
- Force threshold: F_err < 1e-5
- Stress threshold: stress_err < 1e-4 (PBC only)

| backend | system | pbc | N_atoms | N_edges | mode | peak_mem_GB | time_ms | atoms/s | edges/s | total_E_err | E/atom | F_err | stress_err | E_pass | F_pass | S_pass | status |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| PyTorch | 100 atoms | False | 100 | 338 | energy | 0.025 | 8.1 | 12359 | 41774 | 5.10e-07 | 5.10e-09 | - | - | True | - | - | OK |
| TensorFlow | 100 atoms | False | 100 | 338 | energy | 0.037 | 237.4 | 421 | 1424 | 5.10e-07 | 5.10e-09 | - | - | True | - | - | OK |
| SavedModel | 100 atoms | False | 100 | 338 | energy | 0.159 | 33.2 | 3009 | 10172 | 5.10e-07 | 5.10e-09 | - | - | True | - | - | OK |
| PyTorch | 100 atoms | False | 100 | 338 | energy_forces | 0.051 | 28.2 | 3547 | 11990 | 5.10e-07 | 5.10e-09 | 3.47e-08 | - | True | True | - | OK |
| TensorFlow | 100 atoms | False | 100 | 338 | energy_forces | 0.126 | 397.5 | 252 | 850 | 5.10e-07 | 5.10e-09 | 3.47e-08 | - | True | True | - | OK |
| SavedModel | 100 atoms | False | 100 | 338 | energy_forces | 0.184 | 59.6 | 1677 | 5669 | 5.10e-07 | 5.10e-09 | 3.47e-08 | - | True | True | - | OK |
| PyTorch | 500 atoms | False | 500 | 2202 | energy | 0.078 | 12.4 | 40179 | 176950 | 2.33e-06 | 4.67e-09 | - | - | True | - | - | OK |
| TensorFlow | 500 atoms | False | 500 | 2202 | energy | 0.131 | 236.5 | 2114 | 9312 | 2.33e-06 | 4.67e-09 | - | - | True | - | - | OK |
| SavedModel | 500 atoms | False | 500 | 2202 | energy | 0.849 | 89.3 | 5601 | 24665 | 2.33e-06 | 4.67e-09 | - | - | True | - | - | OK |
| PyTorch | 500 atoms | False | 500 | 2202 | energy_forces | 0.121 | 29.5 | 16936 | 74588 | 2.33e-06 | 4.67e-09 | 6.35e-08 | - | True | True | - | OK |
| TensorFlow | 500 atoms | False | 500 | 2202 | energy_forces | 0.551 | 494.5 | 1011 | 4453 | 2.33e-06 | 4.67e-09 | 6.35e-08 | - | True | True | - | OK |
| SavedModel | 500 atoms | False | 500 | 2202 | energy_forces | 0.859 | 330.9 | 1511 | 6654 | 2.33e-06 | 4.67e-09 | 6.35e-08 | - | True | True | - | OK |
| PyTorch | 1000 atoms | False | 1000 | 4752 | energy | 0.160 | 22.9 | 43718 | 207748 | 4.26e-06 | 4.26e-09 | - | - | True | - | - | OK |
| TensorFlow | 1000 atoms | False | 1000 | 4752 | energy | 0.261 | 332.2 | 3010 | 14303 | 4.26e-06 | 4.26e-09 | - | - | True | - | - | OK |
| SavedModel | 1000 atoms | False | 1000 | 4752 | energy | 1.539 | 288.4 | 3468 | 16479 | 4.26e-06 | 4.26e-09 | - | - | True | - | - | OK |
| PyTorch | 1000 atoms | False | 1000 | 4752 | energy_forces | 0.219 | 43.9 | 22788 | 108287 | 4.26e-06 | 4.26e-09 | 5.53e-08 | - | True | True | - | OK |
| TensorFlow | 1000 atoms | False | 1000 | 4752 | energy_forces | 1.115 | 497.8 | 2009 | 9547 | 4.26e-06 | 4.26e-09 | 5.53e-08 | - | True | True | - | OK |
| SavedModel | 1000 atoms | False | 1000 | 4752 | energy_forces | 1.679 | 471.6 | 2120 | 10076 | 4.26e-06 | 4.26e-09 | 5.53e-08 | - | True | True | - | OK |
| PyTorch | 100 atoms PBC | True | 100 | 2566 | energy | 0.031 | 10.6 | 9391 | 240978 | 4.48e-07 | 4.48e-09 | - | - | True | - | - | OK |
| TensorFlow | 100 atoms PBC | True | 100 | 2566 | energy | 0.037 | 232.6 | 430 | 11034 | 4.48e-07 | 4.48e-09 | - | - | True | - | - | OK |
| SavedModel | 100 atoms PBC | True | 100 | 2566 | energy | 0.191 | 34.3 | 2917 | 74848 | 4.48e-07 | 4.48e-09 | - | - | True | - | - | OK |
| PyTorch | 100 atoms PBC | True | 100 | 2566 | energy_forces | 0.080 | 26.7 | 3742 | 96011 | 4.48e-07 | 4.48e-09 | 5.24e-08 | - | True | True | - | OK |
| TensorFlow | 100 atoms PBC | True | 100 | 2566 | energy_forces | 0.269 | 399.3 | 250 | 6426 | 4.48e-07 | 4.48e-09 | 5.24e-08 | - | True | True | - | OK |
| SavedModel | 100 atoms PBC | True | 100 | 2566 | energy_forces | 0.219 | 74.3 | 1346 | 34530 | 4.48e-07 | 4.48e-09 | 5.24e-08 | - | True | True | - | OK |
| PyTorch | 100 atoms PBC | True | 100 | 2566 | energy_forces_stress | 0.080 | 28.2 | 3543 | 90926 | 4.48e-07 | 4.48e-09 | 5.24e-08 | 1.10e-10 | True | True | True | OK |
| TensorFlow | 100 atoms PBC | True | 100 | 2566 | energy_forces_stress | 0.270 | 592.0 | 169 | 4334 | 4.48e-07 | 4.48e-09 | 5.24e-08 | 1.10e-10 | True | True | True | OK |
| SavedModel | 100 atoms PBC | True | 100 | 2566 | energy_forces_stress | 0.272 | 169.0 | 592 | 15182 | 4.48e-07 | 4.48e-09 | 5.24e-08 | 1.10e-10 | True | True | True | OK |
| PyTorch | 500 atoms PBC | True | 500 | 12970 | energy | 0.105 | 27.5 | 18214 | 472468 | 2.29e-06 | 4.58e-09 | - | - | True | - | - | OK |
| TensorFlow | 500 atoms PBC | True | 500 | 12970 | energy | 0.137 | 270.9 | 1846 | 47882 | 2.29e-06 | 4.58e-09 | - | - | True | - | - | OK |
| SavedModel | 500 atoms PBC | True | 500 | 12970 | energy | 0.869 | 200.6 | 2492 | 64651 | 2.29e-06 | 4.58e-09 | - | - | True | - | - | OK |
| PyTorch | 500 atoms PBC | True | 500 | 12970 | energy_forces | 0.246 | 99.5 | 5025 | 130346 | 2.29e-06 | 4.58e-09 | 1.10e-07 | - | True | True | - | OK |
| TensorFlow | 500 atoms PBC | True | 500 | 12970 | energy_forces | 1.199 | 633.0 | 790 | 20489 | 2.29e-06 | 4.58e-09 | 1.10e-07 | - | True | True | - | OK |
| SavedModel | 500 atoms PBC | True | 500 | 12970 | energy_forces | 1.000 | 444.6 | 1125 | 29171 | 2.29e-06 | 4.58e-09 | 1.10e-07 | - | True | True | - | OK |
| PyTorch | 500 atoms PBC | True | 500 | 12970 | energy_forces_stress | 0.248 | 90.8 | 5507 | 142849 | 2.29e-06 | 4.58e-09 | 1.10e-07 | 7.15e-11 | True | True | True | OK |
| TensorFlow | 500 atoms PBC | True | 500 | 12970 | energy_forces_stress | 1.150 | 806.5 | 620 | 16081 | 2.29e-06 | 4.58e-09 | 1.10e-07 | 7.15e-11 | True | True | True | OK |
| SavedModel | 500 atoms PBC | True | 500 | 12970 | energy_forces_stress | 1.351 | 677.0 | 739 | 19157 | 2.29e-06 | 4.58e-09 | 1.10e-07 | 7.15e-11 | True | True | True | OK |
| PyTorch | crystal4 (ref) | True | 4 | 312 | energy | 0.023 | 10.9 | 368 | 28665 | 5.43e-08 | 1.36e-08 | - | - | True | - | - | OK |
| TensorFlow | crystal4 (ref) | True | 4 | 312 | energy | 0.006 | 269.3 | 15 | 1159 | 5.43e-08 | 1.36e-08 | - | - | True | - | - | OK |
| SavedModel | crystal4 (ref) | True | 4 | 312 | energy | 0.014 | 24.9 | 161 | 12524 | 5.43e-08 | 1.36e-08 | - | - | True | - | - | OK |
| PyTorch | crystal4 (ref) | True | 4 | 312 | energy_forces | 0.029 | 28.1 | 142 | 11088 | 5.43e-08 | 1.36e-08 | 5.81e-17 | - | True | True | - | OK |
| TensorFlow | crystal4 (ref) | True | 4 | 312 | energy_forces | 0.027 | 447.3 | 9 | 697 | 5.43e-08 | 1.36e-08 | 5.81e-17 | - | True | True | - | OK |
| SavedModel | crystal4 (ref) | True | 4 | 312 | energy_forces | 0.016 | 49.7 | 80 | 6272 | 5.43e-08 | 1.36e-08 | 5.81e-17 | - | True | True | - | OK |
| PyTorch | crystal4 (ref) | True | 4 | 312 | energy_forces_stress | 0.029 | 50.5 | 79 | 6173 | 5.43e-08 | 1.36e-08 | 4.34e-17 | 9.63e-09 | True | True | True | OK |
| TensorFlow | crystal4 (ref) | True | 4 | 312 | energy_forces_stress | 0.028 | 683.9 | 6 | 456 | 5.43e-08 | 1.36e-08 | 4.34e-17 | 9.63e-09 | True | True | True | OK |
| SavedModel | crystal4 (ref) | True | 4 | 312 | energy_forces_stress | 0.017 | 73.3 | 55 | 4255 | 5.43e-08 | 1.36e-08 | 4.34e-17 | 9.63e-09 | True | True | True | OK |
