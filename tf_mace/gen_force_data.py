"""
Generate PyTorch MACE reference data for force alignment.

Extends gen_energy_data.py by also computing forces via autograd.

Must run in mace conda environment:
    conda run -n mace python tf_mace/gen_force_data.py
"""

import os
import sys
import numpy as np
import torch

# Fix for PyTorch 2.6+ weights_only issue
_orig_load = torch.load
def _patched_load(f, *args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(f, *args, **kwargs)
torch.load = _patched_load

from e3nn import o3

from mace.modules.models import MACE
from mace.modules.blocks import RealAgnosticResidualInteractionBlock
from mace.tools.scatter import scatter_sum

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REF_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(REF_DIR, exist_ok=True)


def generate_molecule_positions(mol_type, seed=0):
    """Generate random positions for test molecules."""
    rng = np.random.RandomState(seed)
    if mol_type == 'H2O':
        pos = np.array([
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ], dtype=np.float64)
        atomic_numbers = [8, 1, 1]
    elif mol_type == 'CH4':
        pos = np.array([
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ], dtype=np.float64)
        atomic_numbers = [6, 1, 1, 1, 1]
    elif mol_type == 'random8':
        pos = rng.randn(8, 3).astype(np.float64) * 2.0
        atomic_numbers = [1, 6, 8, 1, 6, 1, 8, 1]
    else:
        raise ValueError(f"Unknown mol_type: {mol_type}")
    return pos, atomic_numbers


def build_edge_index(positions, r_max):
    """Build edge index for all pairs within r_max (no PBC)."""
    n = len(positions)
    senders, receivers = [], []
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = np.linalg.norm(positions[j] - positions[i])
                if dist < r_max:
                    senders.append(i)
                    receivers.append(j)
    if len(senders) == 0:
        senders = [0]
        receivers = [1 % n]
    return np.array([senders, receivers], dtype=np.int64)


def generate_case(case_name, num_interactions, correlation, hidden_irreps_str,
                  mol_type, r_max=5.0, num_bessel=8, num_polynomial_cutoff=5,
                  max_ell=2, avg_num_neighbors=8.0):
    """Generate reference data with forces for one test case."""
    print(f"\n{'='*60}")
    print(f"Generating: {case_name} (with forces)")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    positions, atomic_numbers = generate_molecule_positions(mol_type, seed=SEED)
    n_atoms = len(positions)
    unique_z = sorted(set(atomic_numbers))
    num_elements = len(unique_z)
    z_to_idx = {z: i for i, z in enumerate(unique_z)}

    node_attrs_np = np.zeros((n_atoms, num_elements), dtype=np.float64)
    for i, z in enumerate(atomic_numbers):
        node_attrs_np[i, z_to_idx[z]] = 1.0

    edge_index_np = build_edge_index(positions, r_max)
    n_edges = edge_index_np.shape[1]
    batch_np = np.zeros(n_atoms, dtype=np.int32)
    atomic_energies_np = np.random.randn(num_elements).astype(np.float64) * 10.0

    hidden_irreps = o3.Irreps(hidden_irreps_str)
    if isinstance(correlation, int):
        correlation_list = [correlation] * num_interactions
    else:
        correlation_list = correlation

    model = MACE(
        r_max=r_max,
        num_bessel=num_bessel,
        num_polynomial_cutoff=num_polynomial_cutoff,
        max_ell=max_ell,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=num_interactions,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps,
        MLP_irreps=o3.Irreps("16x0e"),
        atomic_energies=atomic_energies_np,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=unique_z,
        correlation=correlation_list,
        gate=None,
        radial_MLP=[64, 64, 64],
        use_last_readout_only=False,
    ).double().to(DEVICE)

    # Forward with force computation
    pos_tensor = torch.tensor(positions, dtype=torch.float64, device=DEVICE, requires_grad=True)
    data = {
        'positions': pos_tensor,
        'node_attrs': torch.tensor(node_attrs_np, dtype=torch.float64, device=DEVICE),
        'edge_index': torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE),
        'batch': torch.tensor(batch_np, dtype=torch.long, device=DEVICE),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long, device=DEVICE),
        'cell': torch.zeros((1, 3, 3), dtype=torch.float64, device=DEVICE),
        'shifts': torch.zeros((n_edges, 3), dtype=torch.float64, device=DEVICE),
        'head': torch.zeros(n_atoms, dtype=torch.long, device=DEVICE),
    }

    output = model(data, compute_force=True)

    energy = output['energy'].detach().cpu().numpy()
    forces = output['forces'].detach().cpu().numpy()
    node_energy = output['node_energy'].detach().cpu().numpy()

    # Save
    save_data = {
        'case_name': np.array(case_name),
        'mol_type': np.array(mol_type),
        'r_max': np.array(r_max),
        'num_bessel': np.array(num_bessel),
        'num_polynomial_cutoff': np.array(num_polynomial_cutoff),
        'max_ell': np.array(max_ell),
        'num_interactions': np.array(num_interactions),
        'num_elements': np.array(num_elements),
        'hidden_irreps_str': np.array(hidden_irreps_str),
        'correlation': np.array(correlation_list),
        'avg_num_neighbors': np.array(avg_num_neighbors),
        'n_atoms': np.array(n_atoms),
        'n_edges': np.array(n_edges),
        'unique_z': np.array(unique_z),
        'positions': positions,
        'node_attrs': node_attrs_np,
        'edge_index': edge_index_np,
        'batch': batch_np,
        'atomic_energies': atomic_energies_np,
        'model_atomic_energies': model.atomic_energies_fn.atomic_energies.cpu().numpy(),
        'total_energy': energy,
        'forces': forces,
        'node_energy': node_energy,
    }

    filepath = os.path.join(REF_DIR, f'force_{case_name}.npz')
    np.savez_compressed(filepath, **save_data)
    print(f"  Saved: {filepath}")
    print(f"  energy={energy}, forces_shape={forces.shape}")
    print(f"  forces_max_abs={np.max(np.abs(forces)):.6f}")

    return filepath


def main():
    print(f"Device: {DEVICE}")

    # Case 1: H2O, 1 interaction
    generate_case('case1_H2O', 1, 2, '4x0e+4x1o+4x2e', 'H2O')
    # Case 2: CH4, 2 interactions
    generate_case('case2_CH4', 2, 2, '4x0e+4x1o+4x2e', 'CH4')
    # Case 3: random8, 2 interactions, correlation=3
    generate_case('case3_random8', 2, 3, '4x0e+4x1o+4x2e', 'random8')
    # Case 4: random8, 2 interactions, larger hidden
    generate_case('case4_random8_large', 2, 3, '8x0e+8x1o+8x2e', 'random8')

    print("\nAll force reference data generated!")


if __name__ == '__main__':
    main()
