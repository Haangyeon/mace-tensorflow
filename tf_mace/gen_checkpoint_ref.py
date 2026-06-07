"""
Generate reference inference data from the small MACE checkpoint.

Rebuilds the model from config with use_reduced_cg=False to match TF,
then runs PyTorch inference on test structures.

Usage:
    conda run -n mace python tf_mace/gen_checkpoint_ref.py
"""

import os
import sys
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')


def rebuild_model_from_state_dict():
    """Rebuild model from state_dict with use_reduced_cg=False."""
    from mace.modules.models import MACE
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock, RealAgnosticInteractionBlock
    import e3nn.o3 as o3

    sd_path = os.path.join(OUTPUT_DIR, 'small_mace_state_dict.pt')
    if not os.path.exists(sd_path):
        print(f"ERROR: {sd_path} not found. Run gen_checkpoint_data.py first.")
        return None

    sd = torch.load(sd_path, map_location='cpu', weights_only=False)

    # Extract config from state_dict
    r_max = float(sd['r_max'])
    num_interactions = int(sd['num_interactions'])
    num_bessel = int(sd['radial_embedding.bessel_fn.bessel_weights'].shape[0])
    num_polynomial_cutoff = int(sd['radial_embedding.cutoff_fn.p'])
    atomic_energies = sd['atomic_energies_fn.atomic_energies'].numpy()
    num_elements = int(atomic_energies.shape[0])

    # Determine hidden_irreps from products.0.linear
    # The output_mask shape tells us the output dim
    # For products[0].linear: output_mask shape = (hidden_irreps.dim,)
    hidden_irreps_dim = int(sd['products.0.linear.output_mask'].shape[0])

    # We know from gen_checkpoint_data.py that hidden_irreps = "16x0e+16x1o+8x2e"
    # dim = 16*1 + 16*3 + 8*5 = 16 + 48 + 40 = 104
    hidden_irreps = o3.Irreps("16x0e+16x1o+8x2e")

    # MLP_irreps from readouts[-1]
    mlp_irreps = o3.Irreps("16x0e")

    # Correlation from products[0] contractions
    correlation = []
    j = 0
    while f'products.0.symmetric_contractions.contractions.{j}.weights_max' in sd:
        # Count U_matrices to determine correlation
        nu = 1
        while f'products.0.symmetric_contractions.contractions.{j}.U_matrix_{nu}' in sd:
            nu += 1
        correlation.append(nu - 1)
        j += 1

    # avg_num_neighbors — use default
    avg_num_neighbors = 8.0

    # radial_MLP from conv_tp_weights layers
    layer_idx = 0
    while f'interactions.0.conv_tp_weights.layer{layer_idx}.weight' in sd:
        layer_idx += 1
    # hs = [num_bessel] + radial_MLP + [weight_numel]
    # layer_idx = len(radial_MLP) + 1
    radial_MLP = [64, 64, 64]  # default

    # max_ell from spherical harmonics
    max_ell = 2

    atomic_numbers = [1, 6, 8, 7]

    model = MACE(
        r_max=r_max,
        num_bessel=num_bessel,
        num_polynomial_cutoff=num_polynomial_cutoff,
        max_ell=max_ell,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticInteractionBlock,
        num_interactions=num_interactions,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps,
        MLP_irreps=mlp_irreps,
        atomic_energies=atomic_energies,
        avg_num_neighbors=avg_num_neighbors,
        atomic_numbers=atomic_numbers,
        correlation=correlation,
        gate=None,
        radial_MLP=radial_MLP,
        apply_cutoff=True,
        use_last_readout_only=False,
        use_reduced_cg=False,
    )

    model = model.double()
    model.load_state_dict(sd, strict=False)
    model.eval()
    return model


def create_test_structures():
    """Create test structures for validation."""
    structures = []

    structures.append({
        'name': 'H2O',
        'positions': np.array([[0.0,0.0,0.0],[0.96,0.0,0.0],[-0.24,0.93,0.0]], dtype=np.float64),
        'node_attrs': np.array([[0,0,1,0],[1,0,0,0],[1,0,0,0]], dtype=np.float64),
        'cell': None, 'pbc': False,
    })

    structures.append({
        'name': 'CH4',
        'positions': np.array([
            [0.0,0.0,0.0],[0.63,0.63,0.63],
            [-0.63,-0.63,0.63],[-0.63,0.63,-0.63],[0.63,-0.63,-0.63]
        ], dtype=np.float64),
        'node_attrs': np.array([[0,1,0,0],[1,0,0,0],[1,0,0,0],[1,0,0,0],[1,0,0,0]], dtype=np.float64),
        'cell': None, 'pbc': False,
    })

    a = 3.0
    structures.append({
        'name': 'crystal4',
        'positions': np.array([[0.0,0.0,0.0],[a/2,a/2,0.0],[a/2,0.0,a/2],[0.0,a/2,a/2]], dtype=np.float64),
        'node_attrs': np.array([[0,1,0,0],[0,0,1,0],[0,1,0,0],[0,0,1,0]], dtype=np.float64),
        'cell': np.array([[a,0,0],[0,a,0],[0,0,a]], dtype=np.float64),
        'pbc': True,
    })

    rng = np.random.RandomState(123)
    pos = rng.randn(8, 3) * 1.5
    na = np.zeros((8, 4), dtype=np.float64)
    for i in range(8):
        na[i, i % 4] = 1.0
    structures.append({
        'name': 'random8',
        'positions': pos,
        'node_attrs': na,
        'cell': None, 'pbc': False,
    })

    return structures


def build_edges_np(positions, r_max, cell=None, pbc=False):
    """Build edge_index and shifts in numpy."""
    from tf_mace.neighbor import build_neighbor_list
    return build_neighbor_list(positions, r_max, cell=cell, pbc=pbc)


def main():
    print("=" * 60)
    print(" Generate Reference Data from Checkpoint")
    print("=" * 60)

    model = rebuild_model_from_state_dict()
    if model is None:
        return

    r_max = float(model.r_max)
    print(f"Model rebuilt with use_reduced_cg=False, r_max={r_max}")

    structures = create_test_structures()

    for struct in structures:
        name = struct['name']
        pos_np = struct['positions']
        na_np = struct['node_attrs']
        cell_np = struct['cell']
        pbc = struct['pbc']

        edge_index_np, shifts_np = build_edges_np(
            pos_np, r_max, cell=cell_np, pbc=pbc)

        pos_t = torch.tensor(pos_np, dtype=torch.float64, requires_grad=True)
        na_t = torch.tensor(na_np, dtype=torch.float64)
        ei_t = torch.tensor(edge_index_np, dtype=torch.int64)
        batch_t = torch.zeros(len(pos_np), dtype=torch.int64)
        shifts_t = torch.tensor(shifts_np, dtype=torch.float64)

        data = {
            'positions': pos_t,
            'edge_index': ei_t,
            'node_attrs': na_t,
            'batch': batch_t,
            'shifts': shifts_t,
            'unit_shifts': shifts_t,
            'ptr': torch.tensor([0, len(pos_np)], dtype=torch.int64),
            'cell': torch.zeros((1, 3, 3), dtype=torch.float64),
        }

        if pbc and cell_np is not None:
            data['cell'] = torch.tensor(cell_np[np.newaxis], dtype=torch.float64)
            data['shifts'] = shifts_t @ torch.tensor(cell_np, dtype=torch.float64)

        try:
            output = model(data, compute_force=True, compute_stress=pbc)
        except Exception as e:
            print(f"  {name}: FAILED - {e}")
            continue

        ref = {
            'positions': pos_np,
            'edge_index': edge_index_np,
            'node_attrs': na_np,
            'batch': np.zeros(len(pos_np), dtype=np.int32),
            'shifts': shifts_np,
            'energy': output['energy'].detach().numpy(),
            'forces': output['forces'].detach().numpy(),
            'node_energy': output['node_energy'].detach().numpy(),
        }

        if pbc and 'stress' in output:
            ref['cell'] = cell_np
            ref['stress'] = output['stress'].detach().numpy()
            ref['virials'] = output['virials'].detach().numpy()

        ref_path = os.path.join(OUTPUT_DIR, f'checkpoint_ref_{name}.npz')
        np.savez(ref_path, **ref)
        print(f"  {name}: Energy={ref['energy'][0]:.6f}, "
              f"F_max={np.max(np.abs(ref['forces'])):.6f}")

    print(f"\nDone!")


if __name__ == '__main__':
    main()
