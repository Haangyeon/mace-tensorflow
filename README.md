# MACE-TF: Faithful TensorFlow Native MACE Reproduction

A 1:1 numerically-aligned TensorFlow 2.x implementation of [MACE](https://github.com/ACEsuit/mace) (Multi-scale Atomic Cluster Expansion) for molecular dynamics.

## Supported Features

- **Energy prediction**: Full MACE forward pass (positions → total energy)
- **Force computation**: Analytical forces via `tf.GradientTape` (F = -dE/dR)
- **Stress/virial computation**: Strain-based approach matching PyTorch MACE
- **PBC (Periodic Boundary Conditions)**: Full support with unit_shifts and cell
- **SavedModel export**: Dynamic-shape SavedModel with `predict_energy`, `predict_forces`, `predict_stress`
- **Checkpoint conversion**: PyTorch MACE checkpoint → TensorFlow weights
- **extxyz data reading**: ASE-compatible extxyz parser
- **Neighbor list construction**: PBC-aware neighbor list with cutoff
- **Batch inference**: Variable atom count and variable edge count batching
- **Float64 precision**: All computations in float64

## Not Supported (Current Version)

- Training / gradient-based optimization
- TFLite / mobile deployment
- Distributed inference
- Low-rank approximations
- Knowledge distillation
- Adaptive routing
- ZBL repulsion
- Long-range interactions (dispersion, electrostatics)
- Multi-GPU inference

## Directory Structure

```
tf_mace/
├── __init__.py              # Package init, exports main classes
├── irreps.py                # Irreducible representation data structure
├── irreps_tools.py          # TP output irreps, reshape utilities
├── cg_coefficients.py       # Clebsch-Gordan coefficient cache
├── spherical_harmonics.py   # Real spherical harmonics
├── radial.py                # BesselBasis, PolynomialCutoff, radial MLP
├── layers.py                # EquivariantLinear, TensorProduct layers
├── symmetric_contraction.py # SymmetricContraction
├── blocks.py                # InteractionBlock, ProductBasisBlock
├── model.py                 # MACEEnergyModel (complete forward pass)
├── stress.py                # Stress/virial computation utilities
├── saved_model.py           # SavedModel export
├── converter.py             # PyTorch MACE checkpoint converter
├── data.py                  # extxyz reading, structure-to-input conversion
├── neighbor.py              # Neighbor list construction for PBC
├── dynamics.py              # Minimal MD utilities (velocity Verlet)
├── utils.py                 # scatter_sum, AtomicEnergiesBlock, etc.
├── ref_data/                # Pre-generated reference data for tests
├── gen_*.py                 # Scripts to generate PyTorch reference data
└── tests/
    ├── test_sc_extended.py
    ├── test_radial.py
    ├── test_interaction.py
    ├── test_energy_forward.py
    ├── test_forces.py
    ├── test_stress.py
    ├── test_savedmodel.py
    ├── test_md_sanity.py
    ├── test_checkpoint_conversion.py
    └── test_real_dataset_inference.py
```

## dtype

All computations use **float64** (`tf.float64`). This is required for numerical alignment with PyTorch MACE at the specified tolerances. Using float32 will significantly degrade accuracy, especially for Clebsch-Gordan contractions and radial MLP computations.

## Precision Alignment with PyTorch MACE

| Quantity | Max Error | Tolerance | Notes |
|---|---:|---:|---|
| Energy (non-PBC) | ~1e-8 | < 1e-6 | Well within tolerance |
| Energy (PBC) | ~9e-8 | < 1e-6 | Well within tolerance |
| Forces | ~6e-8 | < 1e-5 | Well within tolerance |
| Stress | ~5e-9 | < 1e-4 | Well within tolerance |
| SavedModel consistency | ~1e-15 | N/A | Machine precision |

Remaining errors are attributable to e3nn float32 CG coefficients and radial MLP float32 intermediate computations in PyTorch MACE.

## Quick Start

### Install dependencies

```bash
pip install -r requirements-tf.txt
```

### Run tests (no PyTorch required)

All test reference data is pre-generated and included in `tf_mace/ref_data/`.
Tests only require TensorFlow + NumPy.

```bash
# Run individual tests
python tf_mace/tests/test_sc_extended.py          # M1: SymmetricContraction
python tf_mace/tests/test_radial.py               # M2: Radial pipeline
python tf_mace/tests/test_interaction.py           # M3: InteractionBlock
python tf_mace/tests/test_energy_forward.py        # M4: Energy forward
python tf_mace/tests/test_forces.py                # M5: Forces
python tf_mace/tests/test_stress.py                # M6: Stress/virial
python tf_mace/tests/test_savedmodel.py            # M7: SavedModel
python tf_mace/tests/test_md_sanity.py             # M8: MD stability
python tf_mace/tests/test_checkpoint_conversion.py # M9: Checkpoint conversion
python tf_mace/tests/test_real_dataset_inference.py # M10: Real dataset
```

### Load a model from checkpoint

```python
from tf_mace.converter import convert_checkpoint

# Load from .npz + .json format (recommended)
model = convert_checkpoint(
    ckpt_path='checkpoint_state_dict.npz',
    config_path='checkpoint_config.json'
)
```

### Run inference

```python
import tensorflow as tf

# Non-periodic system
inputs = {
    'positions': tf.constant(positions, dtype=tf.float64),   # (N, 3)
    'edge_index': tf.constant(edge_index, dtype=tf.int32),   # (2, E)
    'node_attrs': tf.constant(node_attrs, dtype=tf.float64), # (N, num_elements)
    'batch': tf.constant(batch, dtype=tf.int32),             # (N,)
}
result = model(inputs, compute_force=True)
energy = result['energy']    # (n_graphs,)
forces = result['forces']    # (N, 3)

# Periodic system
inputs['shifts'] = tf.constant(unit_shifts, dtype=tf.float64)  # (E, 3)
inputs['cell'] = tf.constant(cell, dtype=tf.float64)            # (3, 3)
result = model(inputs, compute_force=True, compute_stress=True)
stress = result['stress']    # (n_graphs, 3, 3)
virials = result['virials']  # (n_graphs, 3, 3)
```

### SavedModel export

```python
from tf_mace.saved_model import save_mace_model

# Export (non-periodic)
save_mace_model(model, export_dir='/path/to/saved_model', include_stress=False)

# Export (periodic)
save_mace_model(model, export_dir='/path/to/saved_model', include_stress=True)

# Load and use
loaded = tf.saved_model.load('/path/to/saved_model')

# Energy only
energy = loaded.predict_energy(positions, edge_index, node_attrs, batch)

# Energy + forces
energy, forces = loaded.predict_forces(positions, edge_index, node_attrs, batch)

# Energy + forces + stress (periodic)
energy, forces, stress, virials = loaded.predict_stress(
    positions, edge_index, node_attrs, batch, shifts, cell
)
```

### Force/stress computation

```python
# Forces: F = -dE/dR (computed via tf.GradientTape)
result = model(inputs, compute_force=True)
forces = result['forces']  # (N, 3), negative gradient

# Stress: strain-based approach
# stress = -virials / volume
# virials = -dE/d(displacement)
result = model(inputs, compute_force=True, compute_stress=True)
stress = result['stress']    # (n_graphs, 3, 3)
virials = result['virials']  # (n_graphs, 3, 3)
```

### Checkpoint conversion

```python
# Step 1: Export PyTorch MACE checkpoint to .npz + .json
# (Run in PyTorch environment)
from tf_mace.gen_checkpoint_data import export_checkpoint
export_checkpoint(
    model_path='model.model',  # or 'model.pt'
    output_dir='output/'
)

# Step 2: Load in TensorFlow
from tf_mace.converter import convert_checkpoint
model = convert_checkpoint(
    ckpt_path='output/checkpoint_state_dict.npz',
    config_path='output/checkpoint_config.json'
)
```

### Reading extxyz data

```python
from tf_mace.data import read_extxyz, structure_to_model_inputs

# Read a single structure
structure = read_extxyz('structure.extxyz')

# Convert to model inputs
inputs = structure_to_model_inputs(structure, r_max=5.0)
result = model(inputs, compute_force=True)
```

## Benchmark

WSL2 GPU benchmark comparing PyTorch MACE, TensorFlow eager, and TensorFlow SavedModel.

### Run benchmark

```bash
# Full benchmark (subprocess isolation, ~30 min)
python tf_mace/benchmark.py

# Config consistency test
python tf_mace/test_benchmark_config_consistency.py
```

### Results summary (small MACE checkpoint, float64, RTX 3060 Laptop 6GB)

- **PyTorch**: fastest, lowest memory
- **TensorFlow eager**: slowest (~10-20x vs PyTorch)
- **SavedModel**: ~2-4x faster than TF eager, but still 3-6x slower than PyTorch
- All 45 cases pass correctness validation (E_err < max(1e-6, 1e-8*N), F_err < 1e-5, stress_err < 1e-4)

**NOTE**: These results are for the current small MACE checkpoint only (8x0e+8x1o+8x2e, correlation=3). They do NOT represent MACE-OMAT, MACE-MP, or production-scale model performance.

See [docs/BENCHMARK_WSL2_RTX3060.md](docs/BENCHMARK_WSL2_RTX3060.md) for full details.

## Known Limitations

1. **e3nn float32 CG**: The PyTorch MACE uses e3nn's Clebsch-Gordan coefficients computed in float32, which introduces ~1e-7 errors in the radial MLP and tensor product stages. This is an inherent limitation of the reference implementation, not our TensorFlow port.

2. **No training**: This is an inference-only implementation. Training requires additional infrastructure (optimizer, loss functions, data loaders) not included here.

3. **No built-in neighbor list for production**: The `neighbor.py` module provides a basic neighbor list suitable for testing. For production MD, use ASE or matscipy neighbor lists.

4. **SavedModel retracing**: When calling SavedModel with different-shaped inputs, TensorFlow will retrace the function. This is expected behavior and does not affect correctness.

5. **Single-GPU only**: No multi-GPU or distributed inference support.

6. **No ZBL/long-range**: ZBL repulsive core and long-range dispersion/electrostatic corrections are not implemented.

7. **Checkpoint source**: The validated checkpoint in `tf_mace/ref_data/` was generated by initializing a PyTorch MACE model with fixed random seed (not an officially trained MACE checkpoint). The converter supports the same format as official MACE checkpoints, but official checkpoint conversion has not been separately validated yet.

## Requirements

- Python >= 3.9
- TensorFlow >= 2.12
- NumPy >= 1.24

For checkpoint conversion and reference data generation (requires PyTorch environment):
- PyTorch >= 2.0
- e3nn >= 0.5
- mace-torch (for loading official MACE checkpoints)

## License

This project is a faithful reproduction of the MACE architecture. Please refer to the original [MACE license](https://github.com/ACEsuit/mace/blob/main/LICENSE) for usage terms.
