"""
Generate MACE checkpoint and reference inference data for Milestone 9.

Creates a MACE model, runs inference on test structures, and saves:
1. State dict as .npz (portable, no torch needed for loading)
2. Model config as .json
3. Reference inference data (energy/forces/stress) per structure

Must run in mace conda environment:
    conda run -n mace python tf_mace/gen_checkpoint_data.py

Test structures:
1. H2O molecule (3 atoms, non-periodic)
2. CH4 molecule (5 atoms, non-periodic)
3. PBC crystal (4 atoms, periodic)
4. Random cluster (8 atoms, non-periodic)
5. Batch: H2O + CH4 (8 atoms, 2 graphs)
"""

import os
import sys
import json
import numpy as np
import torch

# Patch for PyTorch 2.6+ weights_only issue
_orig_load = torch.load
def _patched_load(f, *args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(f, *args, **kwargs)
torch.load = _patched_load

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from e3nn import o3
from mace.modules.models import MACE
from mace.modules.blocks import RealAgnosticResidualInteractionBlock
from mace.modules.utils import get_edge_vectors_and_lengths
from mace.tools.scatter import scatter_sum

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42

# Model configuration — matches the larger model from Milestone 4 case4
R_MAX = 5.0
NUM_BESSEL = 8
NUM_POLYNOMIAL_CUTOFF = 5
MAX_ELL = 2
NUM_INTERACTIONS = 2
HIDDEN_IRREPS_STR = '8x0e+8x1o+8x2e'
MLP_IRREPS_STR = '16x0e'
CORRELATION = [3, 3]
ATOMIC_NUMBERS = [1, 6, 8, 7]  # H, C, O, N
NUM_ELEMENTS = len(ATOMIC_NUMBERS)
AVG_NUM_NEIGHBORS = 8.0
RADIAL_MLP = [64, 64, 64]


def create_model():
    """Create a MACE model with fixed seed."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    atomic_energies = np.array([0.0, -1.0, -2.0, -3.0], dtype=np.float64)

    model = MACE(
        r_max=R_MAX,
        num_bessel=NUM_BESSEL,
        num_polynomial_cutoff=NUM_POLYNOMIAL_CUTOFF,
        max_ell=MAX_ELL,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=NUM_INTERACTIONS,
        num_elements=NUM_ELEMENTS,
        hidden_irreps=o3.Irreps(HIDDEN_IRREPS_STR),
        MLP_irreps=o3.Irreps(MLP_IRREPS_STR),
        atomic_energies=atomic_energies,
        avg_num_neighbors=AVG_NUM_NEIGHBORS,
        atomic_numbers=ATOMIC_NUMBERS,
        correlation=CORRELATION,
        gate=None,
        radial_MLP=RADIAL_MLP,
        use_last_readout_only=False,
    ).double()

    return model


def create_test_structures():
    """Create test structures for validation."""
    structures = []

    # 1. H2O molecule
    structures.append({
        'name': 'H2O',
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ], dtype=np.float64),
        'node_attrs': np.array([
            [0, 0, 1, 0],  # O
            [1, 0, 0, 0],  # H
            [1, 0, 0, 0],  # H
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # 2. CH4 molecule
    structures.append({
        'name': 'CH4',
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ], dtype=np.float64),
        'node_attrs': np.array([
            [0, 1, 0, 0],  # C
            [1, 0, 0, 0],  # H
            [1, 0, 0, 0],  # H
            [1, 0, 0, 0],  # H
            [1, 0, 0, 0],  # H
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # 3. PBC crystal (simple cubic, 4 atoms)
    a = 3.0
    structures.append({
        'name': 'crystal4',
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/2, a/2, 0.0],
            [a/2, 0.0, a/2],
            [0.0, a/2, a/2],
        ], dtype=np.float64),
        'node_attrs': np.array([
            [0, 1, 0, 0],  # C
            [0, 0, 1, 0],  # O
            [0, 1, 0, 0],  # C
            [0, 0, 1, 0],  # O
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # 4. Random cluster (8 atoms)
    rng = np.random.RandomState(123)
    pos_rand = rng.randn(8, 3) * 1.5
    na_rand = np.zeros((8, 4), dtype=np.float64)
    for i in range(8):
        na_rand[i, i % 4] = 1.0
    structures.append({
        'name': 'random8',
        'positions': pos_rand,
        'node_attrs': na_rand,
        'cell': None,
        'pbc': False,
    })

    # 5. Batch: H2O + CH4 (2 graphs)
    structures.append({
        'name': 'batch_H2O_CH4',
        'positions': np.concatenate([
            structures[0]['positions'],
            structures[1]['positions'] + 5.0,  # offset to avoid cross-graph edges
        ], axis=0),
        'node_attrs': np.concatenate([
            structures[0]['node_attrs'],
            structures[1]['node_attrs'],
        ], axis=0),
        'cell': None,
        'pbc': False,
        'batch': np.array([0]*3 + [1]*5, dtype=np.int32),
    })

    return structures


def build_edge_index_np(positions, r_max, cell=None, pbc=False):
    """Build edge_index and unit_shifts in numpy."""
    n_atoms = len(positions)
    edges = []
    unit_shifts_list = []

    if pbc and cell is not None:
        inv_cell = np.linalg.inv(cell)
        for i in range(n_atoms):
            for j in range(n_atoms):
                frac = inv_cell @ (positions[j] - positions[i])
                for sx in range(-2, 3):
                    for sy in range(-2, 3):
                        for sz in range(-2, 3):
                            shift = np.array([sx, sy, sz], dtype=np.float64)
                            frac_shifted = frac + shift
                            cart_shifted = cell @ frac_shifted
                            dist = np.linalg.norm(cart_shifted)
                            if dist < r_max and dist > 1e-8:
                                edges.append([i, j])
                                unit_shifts_list.append(shift)
    else:
        for i in range(n_atoms):
            for j in range(n_atoms):
                if i == j:
                    continue
                dist = np.linalg.norm(positions[j] - positions[i])
                if dist < r_max:
                    edges.append([i, j])
                    unit_shifts_list.append(np.zeros(3, dtype=np.float64))

    if len(edges) == 0:
        return (np.zeros((2, 0), dtype=np.int64),
                np.zeros((0, 3), dtype=np.float64))

    return (np.array(edges, dtype=np.int64).T,
            np.array(unit_shifts_list, dtype=np.float64))


def run_inference(model, structure):
    """Run MACE inference on a structure, returning all outputs."""
    pos_np = structure['positions']
    na_np = structure['node_attrs']
    cell_np = structure.get('cell')
    pbc = structure.get('pbc', False)
    batch_np = structure.get('batch', np.zeros(len(pos_np), dtype=np.int32))

    edge_index_np, unit_shifts_np = build_edge_index_np(
        pos_np, model.r_max, cell=cell_np if pbc else None, pbc=pbc)

    pos_t = torch.tensor(pos_np, dtype=torch.float64, requires_grad=True)
    na_t = torch.tensor(na_np, dtype=torch.float64)
    ei_t = torch.tensor(edge_index_np, dtype=torch.int64)
    batch_t = torch.tensor(batch_np, dtype=torch.int64)
    unit_shifts_t = torch.tensor(unit_shifts_np, dtype=torch.float64)

    n_edges = edge_index_np.shape[1]

    # Compute ptr (graph pointers) from batch
    n_graphs = int(batch_np.max()) + 1
    ptr_list = [0]
    for g in range(1, n_graphs + 1):
        ptr_list.append(int(np.sum(batch_np < g)))
    ptr_t = torch.tensor(ptr_list, dtype=torch.int64)

    data = {
        'positions': pos_t,
        'node_attrs': na_t,
        'edge_index': ei_t,
        'batch': batch_t,
        'ptr': ptr_t,
        'cell': torch.zeros((n_graphs, 3, 3), dtype=torch.float64),
        'shifts': torch.zeros((n_edges, 3), dtype=torch.float64),
        'unit_shifts': unit_shifts_t,
    }

    if pbc and cell_np is not None:
        data['cell'] = torch.tensor(cell_np[np.newaxis], dtype=torch.float64)
        data['shifts'] = unit_shifts_t @ torch.tensor(cell_np, dtype=torch.float64)

    compute_stress = pbc
    output = model(data, compute_force=True, compute_stress=compute_stress)

    result = {
        'positions': pos_np,
        'edge_index': edge_index_np,
        'node_attrs': na_np,
        'batch': batch_np,
        'unit_shifts': unit_shifts_np,
        'energy': output['energy'].detach().numpy(),
        'forces': output['forces'].detach().numpy(),
        'node_energy': output['node_energy'].detach().numpy(),
    }

    if pbc and cell_np is not None:
        result['cell'] = cell_np
        result['shifts'] = unit_shifts_np  # unit_shifts (integer)
        if 'stress' in output:
            result['stress'] = output['stress'].detach().numpy()
        if 'virials' in output:
            result['virials'] = output['virials'].detach().numpy()

    return result


def save_state_dict_as_npz(model, path):
    """Save model state_dict as .npz (portable, no torch needed for loading)."""
    sd = model.state_dict()
    np_dict = {}
    for key, val in sd.items():
        np_dict[key] = val.cpu().numpy()
    np.savez_compressed(path, **np_dict)
    return len(np_dict)


def save_config_as_json(path):
    """Save model config as .json."""
    config = {
        'r_max': R_MAX,
        'num_bessel': NUM_BESSEL,
        'num_polynomial_cutoff': NUM_POLYNOMIAL_CUTOFF,
        'max_ell': MAX_ELL,
        'num_interactions': NUM_INTERACTIONS,
        'num_elements': NUM_ELEMENTS,
        'hidden_irreps': HIDDEN_IRREPS_STR,
        'MLP_irreps': MLP_IRREPS_STR,
        'correlation': CORRELATION,
        'atomic_numbers': ATOMIC_NUMBERS,
        'avg_num_neighbors': AVG_NUM_NEIGHBORS,
        'radial_MLP': RADIAL_MLP,
        'atomic_energies': [0.0, -1.0, -2.0, -3.0],
        'apply_cutoff': True,
        'use_last_readout_only': False,
    }
    with open(path, 'w') as f:
        json.dump(config, f, indent=2)
    return config


def main():
    print("=" * 60)
    print(" Generate MACE Checkpoint + Reference Data (Milestone 9)")
    print("=" * 60)

    # Create model
    model = create_model()
    model.eval()
    print(f"\nModel created: {type(model).__name__}")
    print(f"  r_max={R_MAX}, num_interactions={NUM_INTERACTIONS}")
    print(f"  hidden_irreps={HIDDEN_IRREPS_STR}, correlation={CORRELATION}")

    # Save state dict as .npz
    sd_path = os.path.join(OUTPUT_DIR, 'checkpoint_state_dict.npz')
    n_keys = save_state_dict_as_npz(model, sd_path)
    print(f"\nState dict saved: {sd_path} ({n_keys} keys)")

    # Save config as .json
    config_path = os.path.join(OUTPUT_DIR, 'checkpoint_config.json')
    save_config_as_json(config_path)
    print(f"Config saved: {config_path}")

    # Also save as .pt for reference (can be loaded by torch)
    pt_path = os.path.join(OUTPUT_DIR, 'small_mace_state_dict.pt')
    torch.save(model.state_dict(), pt_path)
    print(f"PT state dict saved: {pt_path}")

    # Run inference on test structures
    structures = create_test_structures()
    print(f"\nRunning inference on {len(structures)} test structures...")

    for struct in structures:
        name = struct['name']
        print(f"\n  {name} ({len(struct['positions'])} atoms, PBC={struct.get('pbc', False)})")
        result = run_inference(model, struct)

        # Save reference data
        ref_path = os.path.join(OUTPUT_DIR, f'checkpoint_ref_{name}.npz')
        np.savez(ref_path, **result)
        print(f"    Energy: {result['energy']}")
        print(f"    Forces max: {np.max(np.abs(result['forces'])):.6f}")
        if struct.get('pbc') and 'stress' in result:
            print(f"    Stress max: {np.max(np.abs(result['stress'])):.6e}")
        print(f"    Saved: {ref_path}")

    print(f"\n{'='*60}")
    print(" Done! Checkpoint and reference data generated.")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
