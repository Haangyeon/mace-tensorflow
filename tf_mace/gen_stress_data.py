"""
Generate PyTorch MACE reference data for stress/virial alignment.

Creates periodic systems and computes stress via autograd.

Must run in mace conda environment:
    conda run -n mace python tf_mace/gen_stress_data.py
"""

import os
import numpy as np
import torch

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
from mace.modules.utils import get_edge_vectors_and_lengths

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REF_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(REF_DIR, exist_ok=True)


def build_periodic_edge_index(positions, cell, r_max):
    """Build edge index with PBC shifts for a periodic system."""
    n = len(positions)
    # Replicate cell for shift search
    cell_inv = np.linalg.inv(cell)
    senders, receivers, shifts_list = [], [], []

    for i in range(n):
        for j in range(n):
            # Compute fractional distance
            rij = positions[j] - positions[i]
            sij = rij @ cell_inv.T
            # Search over neighboring cells
            for a in range(-1, 2):
                for b in range(-1, 2):
                    for c in range(-1, 2):
                        shift = np.array([a, b, c], dtype=np.float64)
                        rij_shifted = rij - shift @ cell
                        dist = np.linalg.norm(rij_shifted)
                        if dist < r_max and dist > 1e-8:
                            senders.append(i)
                            receivers.append(j)
                            shifts_list.append(shift)

    if len(senders) == 0:
        senders = [0]
        receivers = [1 % n]
        shifts_list = [np.array([0., 0., 0.])]

    return (np.array([senders, receivers], dtype=np.int64),
            np.array(shifts_list, dtype=np.float64))


def generate_case(case_name, num_interactions, correlation, hidden_irreps_str,
                  n_atoms=4, r_max=5.0, num_bessel=8, num_polynomial_cutoff=5,
                  max_ell=2, avg_num_neighbors=8.0):
    """Generate periodic reference data with stress."""
    print(f"\n{'='*60}")
    print(f"Generating: {case_name} (with stress)")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Create cubic cell
    cell_np = np.eye(3, dtype=np.float64) * 6.0  # 6 Angstrom cubic cell

    # Random positions inside cell
    rng = np.random.RandomState(SEED)
    positions_np = rng.rand(n_atoms, 3).astype(np.float64) * 5.0  # inside cell

    # Random elements (H, C, O)
    z_choices = [1, 6, 8]
    atomic_numbers = [z_choices[i % 3] for i in range(n_atoms)]

    unique_z = sorted(set(atomic_numbers))
    num_elements = len(unique_z)
    z_to_idx = {z: i for i, z in enumerate(unique_z)}

    node_attrs_np = np.zeros((n_atoms, num_elements), dtype=np.float64)
    for i, z in enumerate(atomic_numbers):
        node_attrs_np[i, z_to_idx[z]] = 1.0

    # Build PBC edge index
    edge_index_np, shifts_np = build_periodic_edge_index(positions_np, cell_np, r_max)
    n_edges = edge_index_np.shape[1]

    batch_np = np.zeros(n_atoms, dtype=np.int32)
    atomic_energies_np = rng.randn(num_elements).astype(np.float64) * 10.0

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

    # Forward with stress
    pos_tensor = torch.tensor(positions_np, dtype=torch.float64, device=DEVICE, requires_grad=True)
    cell_tensor = torch.tensor(cell_np, dtype=torch.float64, device=DEVICE, requires_grad=True)

    data = {
        'positions': pos_tensor,
        'node_attrs': torch.tensor(node_attrs_np, dtype=torch.float64, device=DEVICE),
        'edge_index': torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE),
        'batch': torch.tensor(batch_np, dtype=torch.long, device=DEVICE),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long, device=DEVICE),
        'cell': cell_tensor.unsqueeze(0),  # (1, 3, 3)
        'shifts': torch.tensor(shifts_np, dtype=torch.float64, device=DEVICE),
        'unit_shifts': torch.tensor(shifts_np, dtype=torch.float64, device=DEVICE),
        'head': torch.zeros(n_atoms, dtype=torch.long, device=DEVICE),
    }

    output = model(data, compute_force=True, compute_stress=True)

    energy = output['energy'].detach().cpu().numpy()
    forces = output['forces'].detach().cpu().numpy()
    stress = output['stress'].detach().cpu().numpy() if output['stress'] is not None else None
    virials = output['virials'].detach().cpu().numpy() if output['virials'] is not None else None

    # Also compute virial via autograd manually for verification
    # virial = dE/d(cell)
    if cell_tensor.grad is not None:
        virial_manual = cell_tensor.grad.cpu().numpy()
    else:
        virial_manual = None

    save_data = {
        'case_name': np.array(case_name),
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
        'positions': positions_np,
        'node_attrs': node_attrs_np,
        'edge_index': edge_index_np,
        'batch': batch_np,
        'shifts': shifts_np,
        'cell': cell_np,
        'atomic_energies': atomic_energies_np,
        'model_atomic_energies': model.atomic_energies_fn.atomic_energies.cpu().numpy(),
        'total_energy': energy,
        'forces': forces,
        'stress': stress,
        'virials': virials,
        'virial_manual': virial_manual if virial_manual is not None else np.zeros((3, 3)),
        'volume': np.abs(np.linalg.det(cell_np)),
    }

    # ---- Save model weights (same as gen_energy_data.py) ----
    # Node embedding
    save_data['node_embedding_weight_flat'] = model.node_embedding.linear.weight.data.cpu().numpy()

    # Per-interaction weights
    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'
        # skip_tp
        save_data[f'{prefix}_skip_tp_weight_flat'] = interaction.skip_tp.weight.data.cpu().numpy()
        save_data[f'{prefix}_skip_tp_weight_numel'] = np.array(interaction.skip_tp.weight_numel)
        # linear_up
        save_data[f'{prefix}_linear_up_weight_flat'] = interaction.linear_up.weight.data.cpu().numpy()
        if interaction.linear_up.bias is not None:
            save_data[f'{prefix}_linear_up_bias_flat'] = interaction.linear_up.bias.data.cpu().numpy()
        else:
            save_data[f'{prefix}_linear_up_bias_flat'] = np.array([])
        # conv_tp_weights
        hs = interaction.conv_tp_weights.hs
        save_data[f'{prefix}_conv_tp_weights_hs'] = np.array(hs)
        for j in range(len(hs) - 1):
            layer = getattr(interaction.conv_tp_weights, f'layer{j}')
            save_data[f'{prefix}_conv_tp_weights_layer{j}_weight'] = layer.weight.data.cpu().numpy()
            save_data[f'{prefix}_conv_tp_weights_layer{j}_h_in'] = np.array(layer.h_in)
            save_data[f'{prefix}_conv_tp_weights_layer{j}_var_in'] = np.array(layer.var_in)
            save_data[f'{prefix}_conv_tp_weights_layer{j}_var_out'] = np.array(layer.var_out)
            save_data[f'{prefix}_conv_tp_weights_layer{j}_has_act'] = np.array(layer.act is not None)
        # linear (post-linear)
        save_data[f'{prefix}_linear_weight_flat'] = interaction.linear.weight.data.cpu().numpy()
        if interaction.linear.bias is not None:
            save_data[f'{prefix}_linear_bias_flat'] = interaction.linear.bias.data.cpu().numpy()
        else:
            save_data[f'{prefix}_linear_bias_flat'] = np.array([])

    # Per-product weights
    for i, product in enumerate(model.products):
        prefix = f'product{i}'
        sc_prefix = f'{prefix}_sc'
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            save_data[f'{sc_prefix}_contraction{j}_weights_max'] = contraction.weights_max.data.cpu().numpy()
            for k, w in enumerate(contraction.weights):
                save_data[f'{sc_prefix}_contraction{j}_weights_{k}'] = w.data.cpu().numpy()
            for nu in range(1, contraction.correlation + 1):
                U_attr = f'U_matrix_{nu}'
                if hasattr(contraction, U_attr):
                    U_val = getattr(contraction, U_attr)
                    save_data[f'{sc_prefix}_contraction{j}_U_{nu}'] = U_val.cpu().numpy() if isinstance(U_val, torch.Tensor) else np.array(U_val)
        save_data[f'{prefix}_linear_weight_flat'] = product.linear.weight.data.cpu().numpy()
        if product.linear.bias is not None:
            save_data[f'{prefix}_linear_bias_flat'] = product.linear.bias.data.cpu().numpy()
        else:
            save_data[f'{prefix}_linear_bias_flat'] = np.array([])

    # Readout weights
    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        if hasattr(readout, 'linear_1'):
            save_data[f'{prefix}_linear_1_weight_flat'] = readout.linear_1.weight.data.cpu().numpy()
            if readout.linear_1.bias is not None:
                save_data[f'{prefix}_linear_1_bias_flat'] = readout.linear_1.bias.data.cpu().numpy()
            else:
                save_data[f'{prefix}_linear_1_bias_flat'] = np.array([])
            save_data[f'{prefix}_linear_2_weight_flat'] = readout.linear_2.weight.data.cpu().numpy()
            if readout.linear_2.bias is not None:
                save_data[f'{prefix}_linear_2_bias_flat'] = readout.linear_2.bias.data.cpu().numpy()
            else:
                save_data[f'{prefix}_linear_2_bias_flat'] = np.array([])
            save_data[f'{prefix}_is_nonlinear'] = np.array(True)
        else:
            save_data[f'{prefix}_weight_flat'] = readout.linear.weight.data.cpu().numpy()
            if readout.linear.bias is not None:
                save_data[f'{prefix}_bias_flat'] = readout.linear.bias.data.cpu().numpy()
            else:
                save_data[f'{prefix}_bias_flat'] = np.array([])
            save_data[f'{prefix}_is_nonlinear'] = np.array(False)

    filepath = os.path.join(REF_DIR, f'stress_{case_name}.npz')
    np.savez_compressed(filepath, **save_data)
    print(f"  Saved: {filepath}")
    print(f"  energy={energy}, forces_shape={forces.shape}")
    print(f"  stress_shape={stress.shape if stress is not None else 'None'}")
    print(f"  volume={np.abs(np.linalg.det(cell_np)):.2f}")

    return filepath


def main():
    print(f"Device: {DEVICE}")

    # Case 1: 4 atoms, 1 interaction
    generate_case('case1_periodic4', 1, 2, '4x0e+4x1o+4x2e', n_atoms=4)
    # Case 2: 8 atoms, 2 interactions
    generate_case('case2_periodic8', 2, 2, '4x0e+4x1o+4x2e', n_atoms=8)

    print("\nAll stress reference data generated!")


if __name__ == '__main__':
    main()
