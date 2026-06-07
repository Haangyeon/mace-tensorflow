"""
Generate PyTorch MACE reference data for energy forward alignment.

Creates a complete MACE model and runs forward pass, saving all
intermediate results and weights for TF alignment testing.

Must run in mace conda environment with GPU:
    conda run -n mace python tf_mace/gen_energy_data.py

Test systems:
1. H2O (3 atoms)
2. CH4 (5 atoms)
3. Random 8-atom cluster
4. Batch: H2O + CH4 (8 atoms total)

Model configurations:
Case 1: num_interactions=1, correlation=2, hidden_irreps="4x0e+4x1o+4x2e"
Case 2: num_interactions=2, correlation=2, hidden_irreps="4x0e+4x1o+4x2e"
Case 3: num_interactions=2, correlation=3, hidden_irreps="4x0e+4x1o+4x2e"
Case 4: num_interactions=2, correlation=3, hidden_irreps="8x0e+8x1o+8x2e"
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

# Import MACE modules
from mace.modules.models import MACE
from mace.modules.blocks import (
    RealAgnosticResidualInteractionBlock,
    EquivariantProductBasisBlock,
    LinearNodeEmbeddingBlock,
    LinearReadoutBlock,
    AtomicEnergiesBlock,
    RadialEmbeddingBlock,
)
from mace.modules.utils import get_edge_vectors_and_lengths
from mace.tools.scatter import scatter_sum

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
REF_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(REF_DIR, exist_ok=True)


def generate_molecule_positions(mol_type, seed=0):
    """Generate random positions for test molecules."""
    rng = np.random.RandomState(seed)
    if mol_type == 'H2O':
        # O at origin, 2 H nearby
        pos = np.array([
            [0.0, 0.0, 0.0],       # O
            [0.96, 0.0, 0.0],      # H
            [-0.24, 0.93, 0.0],    # H
        ], dtype=np.float64)
        atomic_numbers = [8, 1, 1]
    elif mol_type == 'CH4':
        # C at center, 4 H in tetrahedral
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


def build_edge_index(positions, r_max, atomic_numbers=None):
    """Build edge index for all pairs within r_max (no PBC)."""
    n = len(positions)
    senders = []
    receivers = []
    for i in range(n):
        for j in range(n):
            if i != j:
                dist = np.linalg.norm(positions[j] - positions[i])
                if dist < r_max:
                    senders.append(i)
                    receivers.append(j)
    if len(senders) == 0:
        # Fallback: add at least one dummy edge
        senders = [0]
        receivers = [1 % n]
    return np.array([senders, receivers], dtype=np.int64)


def save_linear_weights(prefix, linear, data_dict):
    """Save e3nn o3.Linear weights in flat format."""
    data_dict[f'{prefix}_weight_flat'] = linear.weight.data.cpu().numpy()
    if hasattr(linear, 'bias') and linear.bias is not None:
        data_dict[f'{prefix}_bias_flat'] = linear.bias.data.cpu().numpy()
    else:
        data_dict[f'{prefix}_bias_flat'] = np.array([])


def save_fc_tp_weights(prefix, fc_tp, data_dict):
    """Save FullyConnectedTensorProduct weights."""
    data_dict[f'{prefix}_weight_flat'] = fc_tp.weight.data.cpu().numpy()
    data_dict[f'{prefix}_weight_numel'] = np.array(fc_tp.weight_numel)
    # Save instructions
    instr_data = []
    for ins in fc_tp.instructions:
        i_in1 = getattr(ins, 'i_in1', getattr(ins, 'i_in', -1))
        i_in2 = getattr(ins, 'i_in2', -1)
        instr_data.append((i_in1, i_in2, ins.i_out, list(ins.path_shape), float(ins.path_weight)))
    data_dict[f'{prefix}_instructions'] = np.array(instr_data, dtype=object)


def save_fc_net_weights(prefix, fc_net, data_dict):
    """Save FullyConnectedNet (RadialMLP) weights."""
    hs = fc_net.hs
    data_dict[f'{prefix}_hs'] = np.array(hs)
    for i in range(len(hs) - 1):
        layer = getattr(fc_net, f'layer{i}')
        data_dict[f'{prefix}_layer{i}_weight'] = layer.weight.data.cpu().numpy()
        data_dict[f'{prefix}_layer{i}_h_in'] = np.array(layer.h_in)
        data_dict[f'{prefix}_layer{i}_h_out'] = np.array(layer.h_out)
        data_dict[f'{prefix}_layer{i}_var_in'] = np.array(layer.var_in)
        data_dict[f'{prefix}_layer{i}_var_out'] = np.array(layer.var_out)
        data_dict[f'{prefix}_layer{i}_has_act'] = np.array(layer.act is not None)


def save_sc_weights(prefix, sc, data_dict):
    """Save SymmetricContraction weights."""
    for i, contraction in enumerate(sc.contractions):
        data_dict[f'{prefix}_contraction{i}_weights_max'] = contraction.weights_max.data.cpu().numpy()
        for j, w in enumerate(contraction.weights):
            data_dict[f'{prefix}_contraction{i}_weights_{j}'] = w.data.cpu().numpy()
        for nu in range(1, contraction.correlation + 1):
            # MACE stores U as attributes: U_matrix_1, U_matrix_2, ...
            U_attr = f'U_matrix_{nu}'
            if hasattr(contraction, U_attr):
                U_val = getattr(contraction, U_attr)
                data_dict[f'{prefix}_contraction{i}_U_{nu}'] = U_val.cpu().numpy() if isinstance(U_val, torch.Tensor) else np.array(U_val)
            elif hasattr(contraction, 'U_matrices') and nu in contraction.U_matrices:
                data_dict[f'{prefix}_contraction{i}_U_{nu}'] = contraction.U_matrices[nu].cpu().numpy()


def save_tp_uvU_weights(prefix, tp, data_dict):
    """Save TensorProduct (uvu mode) weights."""
    data_dict[f'{prefix}_weight_numel'] = np.array(tp.weight_numel)
    # UVU mode: no internal weights, weights come from conv_tp_weights


def generate_case(case_name, num_interactions, correlation, hidden_irreps_str,
                  mol_type, r_max=5.0, num_bessel=8, num_polynomial_cutoff=5,
                  max_ell=2, avg_num_neighbors=8.0):
    """Generate reference data for one test case."""
    print(f"\n{'='*60}")
    print(f"Generating: {case_name}")
    print(f"  num_interactions={num_interactions}, correlation={correlation}")
    print(f"  hidden_irreps={hidden_irreps_str}, mol={mol_type}")
    print(f"  Device: {DEVICE}")
    print(f"{'='*60}")

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    # Generate molecule
    positions, atomic_numbers = generate_molecule_positions(mol_type, seed=SEED)
    n_atoms = len(positions)

    # Unique elements
    unique_z = sorted(set(atomic_numbers))
    num_elements = len(unique_z)
    z_to_idx = {z: i for i, z in enumerate(unique_z)}

    # Build node_attrs (one-hot)
    node_attrs_np = np.zeros((n_atoms, num_elements), dtype=np.float64)
    for i, z in enumerate(atomic_numbers):
        node_attrs_np[i, z_to_idx[z]] = 1.0

    # Build edge_index
    edge_index_np = build_edge_index(positions, r_max)
    n_edges = edge_index_np.shape[1]

    # Batch (single molecule → all zeros)
    batch_np = np.zeros(n_atoms, dtype=np.int32)

    # Atomic energies (random but fixed)
    atomic_energies_np = np.random.randn(num_elements).astype(np.float64) * 10.0

    # Create MACE model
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

    # Prepare input data dict (MACE format)
    data = {
        'positions': torch.tensor(positions, dtype=torch.float64, device=DEVICE).requires_grad_(True),
        'node_attrs': torch.tensor(node_attrs_np, dtype=torch.float64, device=DEVICE),
        'edge_index': torch.tensor(edge_index_np, dtype=torch.long, device=DEVICE),
        'batch': torch.tensor(batch_np, dtype=torch.long, device=DEVICE),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long, device=DEVICE),
        'cell': torch.zeros((1, 3, 3), dtype=torch.float64, device=DEVICE),
        'shifts': torch.zeros((n_edges, 3), dtype=torch.float64, device=DEVICE),
        'head': torch.zeros(n_atoms, dtype=torch.long, device=DEVICE),
    }

    # Run forward pass (no force computation)
    with torch.no_grad():
        output = model(data, compute_force=False)

    # ---- Compute intermediate results for alignment ----
    with torch.no_grad():
        # Edge vectors/lengths
        vectors, lengths = get_edge_vectors_and_lengths(
            positions=data['positions'],
            edge_index=data['edge_index'],
            shifts=data['shifts'],
        )

        # Edge attrs (spherical harmonics)
        edge_attrs = model.spherical_harmonics(vectors)

        # Edge feats (radial embedding)
        edge_feats, cutoff = model.radial_embedding(
            lengths, data['node_attrs'], data['edge_index'], model.atomic_numbers
        )

        # Node embedding
        node_feats_init = model.node_embedding(data['node_attrs'])

        # E0
        node_e0 = model.atomic_energies_fn(data['node_attrs'])[:, 0]  # single head
        e0 = scatter_sum(node_e0, data['batch'], dim=0, dim_size=1)

        # Per-layer intermediates
        node_feats = node_feats_init.clone()
        node_feats_list = []
        layer_results = []
        for i, (interaction, product) in enumerate(zip(model.interactions, model.products)):
            # Compute intermediates for debugging the conv_tp output ordering
            # Step 1: skip connection
            sc = interaction.skip_tp(node_feats, data['node_attrs'])

            # Step 2: linear_up
            node_feats_up = interaction.linear_up(node_feats)

            # Step 3: tp_weights from radial MLP (with cutoff)
            tp_weights_i = interaction.conv_tp_weights(edge_feats)
            if cutoff is not None:
                tp_weights_i = tp_weights_i * cutoff

            # Step 4: conv_tp (UVU tensor product per edge)
            sender_feats = node_feats_up[data['edge_index'][0]]
            mji = interaction.conv_tp(sender_feats, edge_attrs, tp_weights_i)

            # Step 5: scatter sum (aggregate per-edge messages to nodes)
            message = scatter_sum(src=mji, index=data['edge_index'][1], dim=0, dim_size=n_atoms)

            # Step 6-7: post-linear + avg_num_neighbors + reshape (via interaction block)
            node_feats_3d, sc = interaction(
                node_attrs=data['node_attrs'],
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=data['edge_index'],
                cutoff=cutoff,
            )

            node_feats = product(
                node_feats=node_feats_3d,
                sc=sc,
                node_attrs=data['node_attrs'],
            )
            node_feats_list.append(node_feats)
            layer_results.append({
                'interaction_out': node_feats_3d.cpu().numpy(),
                'sc': sc.cpu().numpy(),
                'product_out': node_feats.cpu().numpy(),
                'node_feats_up': node_feats_up.cpu().numpy(),
                'mji': mji.cpu().numpy(),
                'message': message.cpu().numpy(),
            })

        # Readout - matches MACE forward logic
        # use_last_readout_only=False: each layer has a readout
        # feat_idx = -1 if only 1 readout, else i
        node_es_list = []
        readout_energy_list = []
        for i, readout in enumerate(model.readouts):
            feat_idx = -1 if len(model.readouts) == 1 else i
            # Single head: readout(x) returns (n_atoms, 1), take [:, 0]
            node_es_i = readout(node_feats_list[feat_idx])[:, 0]
            readout_energy_i = scatter_sum(node_es_i, data['batch'], dim=0, dim_size=1)
            node_es_list.append(node_es_i)
            readout_energy_list.append(readout_energy_i)

        # Total readout energy per atom and per graph
        if node_es_list:
            node_es = torch.stack(node_es_list, dim=-1).sum(dim=-1)
            readout_energy = torch.stack(readout_energy_list, dim=-1).sum(dim=-1)
        else:
            node_es = torch.zeros(n_atoms, dtype=torch.float64, device=DEVICE)
            readout_energy = torch.zeros(1, dtype=torch.float64, device=DEVICE)

    # ---- Save all data ----
    save_data = {}

    # Configuration
    save_data['case_name'] = np.array(case_name)
    save_data['mol_type'] = np.array(mol_type)
    save_data['r_max'] = np.array(r_max)
    save_data['num_bessel'] = np.array(num_bessel)
    save_data['num_polynomial_cutoff'] = np.array(num_polynomial_cutoff)
    save_data['max_ell'] = np.array(max_ell)
    save_data['num_interactions'] = np.array(num_interactions)
    save_data['num_elements'] = np.array(num_elements)
    save_data['hidden_irreps_str'] = np.array(hidden_irreps_str)
    save_data['correlation'] = np.array(correlation_list)
    save_data['avg_num_neighbors'] = np.array(avg_num_neighbors)
    save_data['n_atoms'] = np.array(n_atoms)
    save_data['n_edges'] = np.array(n_edges)
    save_data['unique_z'] = np.array(unique_z)

    # Input data
    save_data['positions'] = positions
    save_data['node_attrs'] = node_attrs_np
    save_data['edge_index'] = edge_index_np
    save_data['batch'] = batch_np
    save_data['atomic_energies'] = atomic_energies_np

    # Intermediate results
    save_data['vectors'] = vectors.cpu().numpy()
    save_data['lengths'] = lengths.cpu().numpy().squeeze(-1) if lengths.dim() > 1 else lengths.cpu().numpy()
    save_data['edge_attrs'] = edge_attrs.cpu().numpy()
    save_data['edge_feats'] = edge_feats.cpu().numpy()
    save_data['cutoff'] = cutoff.cpu().numpy() if cutoff is not None else np.array([])
    save_data['node_feats_init'] = node_feats_init.cpu().numpy()
    save_data['node_e0'] = node_e0.cpu().numpy()
    save_data['e0'] = e0.cpu().numpy()

    # Per-layer results
    for i, lr in enumerate(layer_results):
        for key, val in lr.items():
            save_data[f'layer{i}_{key}'] = val

    # Readout results
    save_data['readout_node_es'] = node_es.cpu().numpy()
    save_data['readout_energy'] = readout_energy.cpu().numpy()
    # Per-layer readout results
    for i, (node_es_i, readout_energy_i) in enumerate(zip(node_es_list, readout_energy_list)):
        save_data[f'readout{i}_node_es'] = node_es_i.cpu().numpy()
        save_data[f'readout{i}_energy'] = readout_energy_i.cpu().numpy()

    # Final output
    save_data['total_energy'] = output['energy'].cpu().numpy()
    save_data['node_energy'] = output['node_energy'].cpu().numpy()

    # ---- Save model weights ----
    # Atomic energies
    save_data['model_atomic_energies'] = model.atomic_energies_fn.atomic_energies.cpu().numpy()

    # Node embedding
    save_linear_weights('node_embedding', model.node_embedding.linear, save_data)

    # Spherical harmonics: no weights (pure math)

    # Radial embedding: Bessel + Cutoff
    save_data['bessel_weights'] = model.radial_embedding.bessel_fn.bessel_weights.cpu().numpy()
    save_data['cutoff_p'] = np.array(model.radial_embedding.cutoff_fn.p if isinstance(model.radial_embedding.cutoff_fn.p, int) else model.radial_embedding.cutoff_fn.p.cpu().numpy())

    # Per-interaction weights
    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'
        # skip_tp
        save_fc_tp_weights(f'{prefix}_skip_tp', interaction.skip_tp, save_data)
        # linear_up
        save_linear_weights(f'{prefix}_linear_up', interaction.linear_up, save_data)
        # conv_tp
        save_tp_uvU_weights(f'{prefix}_conv_tp', interaction.conv_tp, save_data)
        # conv_tp irreps and instructions (for debugging output ordering)
        save_data[f'{prefix}_conv_tp_irreps_in1_str'] = np.array(str(interaction.conv_tp.irreps_in1))
        save_data[f'{prefix}_conv_tp_irreps_in2_str'] = np.array(str(interaction.conv_tp.irreps_in2))
        save_data[f'{prefix}_conv_tp_irreps_out_str'] = np.array(str(interaction.conv_tp.irreps_out))
        save_data[f'{prefix}_conv_tp_n_instructions'] = np.array(len(interaction.conv_tp.instructions))
        instr_list = []
        for idx, instr in enumerate(interaction.conv_tp.instructions):
            i_in1 = int(instr.i_in1)
            i_in2 = int(instr.i_in2)
            i_out = int(instr.i_out)
            path_shape = list(instr.path_shape)
            path_weight = float(instr.path_weight)
            l1 = int(interaction.conv_tp.irreps_in1[i_in1].ir.l)
            l2 = int(interaction.conv_tp.irreps_in2[i_in2].ir.l)
            L = int(interaction.conv_tp.irreps_out[i_out].ir.l)
            instr_list.append((i_in1, i_in2, i_out, path_shape, path_weight))
            save_data[f'{prefix}_conv_tp_instr_{idx}_i_in1'] = np.array(i_in1)
            save_data[f'{prefix}_conv_tp_instr_{idx}_i_in2'] = np.array(i_in2)
            save_data[f'{prefix}_conv_tp_instr_{idx}_i_out'] = np.array(i_out)
            save_data[f'{prefix}_conv_tp_instr_{idx}_path_shape'] = np.array(path_shape)
            save_data[f'{prefix}_conv_tp_instr_{idx}_path_weight'] = np.array(path_weight)
            save_data[f'{prefix}_conv_tp_instr_{idx}_l1'] = np.array(l1)
            save_data[f'{prefix}_conv_tp_instr_{idx}_l2'] = np.array(l2)
            save_data[f'{prefix}_conv_tp_instr_{idx}_L'] = np.array(L)
        save_data[f'{prefix}_conv_tp_instructions'] = np.array(instr_list, dtype=object)
        # conv_tp_weights (FC-Net)
        save_fc_net_weights(f'{prefix}_conv_tp_weights', interaction.conv_tp_weights, save_data)
        # linear (post-linear)
        save_linear_weights(f'{prefix}_linear', interaction.linear, save_data)

    # Per-product weights
    for i, product in enumerate(model.products):
        prefix = f'product{i}'
        # SymmetricContraction
        save_sc_weights(f'{prefix}_sc', product.symmetric_contractions, save_data)
        # linear
        save_linear_weights(f'{prefix}_linear', product.linear, save_data)

    # Readout weights
    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        if hasattr(readout, 'linear_1'):
            # NonLinearReadoutBlock: linear_1 + activation + linear_2
            save_linear_weights(f'{prefix}_linear_1', readout.linear_1, save_data)
            save_linear_weights(f'{prefix}_linear_2', readout.linear_2, save_data)
            save_data[f'{prefix}_is_nonlinear'] = np.array(True)
        else:
            # LinearReadoutBlock: single linear
            save_linear_weights(prefix, readout.linear, save_data)
            save_data[f'{prefix}_is_nonlinear'] = np.array(False)

    # Save
    filepath = os.path.join(REF_DIR, f'energy_{case_name}.npz')
    np.savez_compressed(filepath, **save_data)
    print(f"  Saved: {filepath}")
    print(f"  n_atoms={n_atoms}, n_edges={n_edges}")
    print(f"  total_energy={output['energy'].cpu().numpy()}")
    print(f"  e0={e0.cpu().numpy()}, readout_energy={readout_energy.cpu().numpy()}")

    return filepath


def main():
    print(f"Device: {DEVICE}")
    print(f"Reference dir: {REF_DIR}")

    # Case 1: num_interactions=1, correlation=2
    generate_case(
        case_name='case1_H2O',
        num_interactions=1,
        correlation=2,
        hidden_irreps_str='4x0e+4x1o+4x2e',
        mol_type='H2O',
    )

    # Case 2: num_interactions=2, correlation=2
    generate_case(
        case_name='case2_CH4',
        num_interactions=2,
        correlation=2,
        hidden_irreps_str='4x0e+4x1o+4x2e',
        mol_type='CH4',
    )

    # Case 3: num_interactions=2, correlation=3
    generate_case(
        case_name='case3_random8',
        num_interactions=2,
        correlation=3,
        hidden_irreps_str='4x0e+4x1o+4x2e',
        mol_type='random8',
    )

    # Case 4: num_interactions=2, correlation=3, larger hidden
    generate_case(
        case_name='case4_random8_large',
        num_interactions=2,
        correlation=3,
        hidden_irreps_str='8x0e+8x1o+8x2e',
        mol_type='random8',
    )

    print("\n\nAll reference data generated successfully!")


if __name__ == '__main__':
    main()
