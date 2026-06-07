"""
Generate InteractionBlock + ProductBasisBlock Reference Data
=============================================================

Saves all intermediate results and weights for 9-level alignment testing.

Run with: conda run -n mace python tf_mace/gen_interaction_data.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if '' in sys.path:
    sys.path.remove('')
if '.' in sys.path:
    sys.path.remove('.')

import torch
_ol = torch.load
def _pl(f, *a, **kw):
    if 'weights_only' not in kw:
        kw['weights_only'] = False
    return _ol(f, *a, **kw)
torch.load = _pl

from e3nn import o3, nn as e3nn_nn
from mace.modules.radial import BesselBasis, PolynomialCutoff
from mace.modules.blocks import (
    RealAgnosticResidualInteractionBlock,
    EquivariantProductBasisBlock,
)
from mace.tools.scatter import scatter_sum

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

torch.set_default_dtype(torch.float64)


def save_linear_weights(prefix, linear, data):
    """Save e3nn.o3.Linear weights.

    e3nn v0.4.4: weight_views is a method returning a generator,
    bias_views does not exist. Must use linear.instructions for bias.
    """
    # Save flat weight and bias
    data[f'{prefix}_weight_flat'] = linear.weight.data.cpu().numpy()
    data[f'{prefix}_weight_numel'] = np.array(linear.weight_numel)

    if linear.bias is not None:
        data[f'{prefix}_bias_flat'] = linear.bias.data.cpu().numpy()
        data[f'{prefix}_bias_numel'] = np.array(linear.bias_numel)

    # Save per-instruction weight views
    for ins_i, ins, w in linear.weight_views(yield_instruction=True):
        l_out = linear.irreps_out[ins.i_out].ir.l
        data[f'{prefix}_weight_ins{ins_i}_l{l_out}'] = w.data.cpu().numpy()
        data[f'{prefix}_weight_ins{ins_i}_path_shape'] = np.array(list(ins.path_shape))
        data[f'{prefix}_weight_ins{ins_i}_path_weight'] = np.array(ins.path_weight)
        data[f'{prefix}_weight_ins{ins_i}_i_in'] = np.array(ins.i_in)
        data[f'{prefix}_weight_ins{ins_i}_i_out'] = np.array(ins.i_out)

    # Save per-instruction bias views (bias instructions have i_in == -1)
    if linear.bias is not None:
        offset = 0
        for ins in linear.instructions:
            if ins.i_in == -1:  # bias instruction
                l_out = linear.irreps_out[ins.i_out].ir.l
                dim = ins.path_shape[0]
                b = linear.bias.narrow(-1, offset, dim)
                data[f'{prefix}_bias_l{l_out}'] = b.data.cpu().numpy()
                offset += dim

    data[f'{prefix}_irreps_in'] = np.array(str(linear.irreps_in))
    data[f'{prefix}_irreps_out'] = np.array(str(linear.irreps_out))
    data[f'{prefix}_n_instructions'] = np.array(len(linear.instructions))


def save_fc_tp_weights(prefix, fc_tp, data):
    """Save e3nn.o3.FullyConnectedTensorProduct weights."""
    data[f'{prefix}_weight_numel'] = np.array(fc_tp.weight_numel)
    # FC-TP has internal weights stored as a flat parameter
    if fc_tp.internal_weights:
        data[f'{prefix}_internal_weight'] = fc_tp.weight.data.cpu().numpy()
    data[f'{prefix}_irreps_in1'] = np.array(str(fc_tp.irreps_in1))
    data[f'{prefix}_irreps_in2'] = np.array(str(fc_tp.irreps_in2))
    data[f'{prefix}_irreps_out'] = np.array(str(fc_tp.irreps_out))
    # Save instructions
    data[f'{prefix}_n_instructions'] = np.array(len(fc_tp.instructions))
    for idx, instr in enumerate(fc_tp.instructions):
        data[f'{prefix}_instr_{idx}_i_in1'] = np.array(instr.i_in1)
        data[f'{prefix}_instr_{idx}_i_in2'] = np.array(instr.i_in2)
        data[f'{prefix}_instr_{idx}_i_out'] = np.array(instr.i_out)
        data[f'{prefix}_instr_{idx}_path_shape'] = np.array(list(instr.path_shape))


def save_fc_net_weights(prefix, fc_net, data):
    """Save e3nn.nn.FullyConnectedNet weights."""
    data[f'{prefix}_hs'] = np.array(fc_net.hs)
    for i in range(len(fc_net.hs) - 1):
        layer = getattr(fc_net, f'layer{i}')
        data[f'{prefix}_layer{i}_weight'] = layer.weight.data.cpu().numpy()
        data[f'{prefix}_layer{i}_h_in'] = np.array(layer.h_in)
        data[f'{prefix}_layer{i}_h_out'] = np.array(layer.h_out)
        data[f'{prefix}_layer{i}_var_in'] = np.array(layer.var_in)
        data[f'{prefix}_layer{i}_var_out'] = np.array(layer.var_out)
        data[f'{prefix}_layer{i}_has_act'] = np.array(layer.act is not None)


def save_sc_weights(prefix, sc, data, correlation=None, num_elements=None):
    """Save SymmetricContraction weights.

    MACE's SymmetricContraction has:
    - sc.contractions: ModuleList of Contraction modules
    - Each Contraction has:
      - weights_max: Parameter for highest correlation
      - weights: ParameterList for lower correlations
      - U_matrix_{nu}: registered buffers
    """
    data[f'{prefix}_irreps_in'] = np.array(str(sc.irreps_in))
    data[f'{prefix}_irreps_out'] = np.array(str(sc.irreps_out))
    if correlation is not None:
        data[f'{prefix}_correlation'] = np.array(correlation)
    if num_elements is not None:
        data[f'{prefix}_num_elements'] = np.array(num_elements)

    # Save each contraction's weights and U matrices
    for i, contraction in enumerate(sc.contractions):
        # weights_max
        data[f'{prefix}_contraction{i}_weights_max'] = contraction.weights_max.data.cpu().numpy()
        # weights (ParameterList for lower-order correlations)
        for j, w in enumerate(contraction.weights):
            data[f'{prefix}_contraction{i}_weights_{j}'] = w.data.cpu().numpy()
        # U matrices (registered as buffers)
        for nu in range(1, contraction.correlation + 1):
            U = contraction.U_tensors(nu)
            data[f'{prefix}_contraction{i}_U_{nu}'] = U.cpu().numpy()


def main():
    print("=" * 60)
    print(" InteractionBlock Reference Data Generation")
    print("=" * 60)

    # Configuration
    num_elements = 3
    hidden_irreps = o3.Irreps("4x0e+4x1o+4x2e")
    correlation = 3
    r_max = 5.0
    num_bessel = 8
    p = 6
    radial_MLP = [64, 64, 64]
    max_ell = 2

    # Derived irreps
    node_attrs_irreps = o3.Irreps(f"{num_elements}x0e")
    node_feats_irreps = o3.Irreps("4x0e")  # Initial: only scalars
    edge_attrs_irreps = o3.Irreps("1x0e+1x1o+1x2e")
    edge_feats_irreps = o3.Irreps(f"{num_bessel}x0e")

    # target_irreps for first interaction
    # In MACE: target_irreps = (sh_irreps * num_features).sort().irreps.simplify()
    sh_irreps = edge_attrs_irreps
    num_features = 4  # same as hidden_irreps multiplicity for 0e
    target_irreps = (sh_irreps * num_features).sort().irreps.simplify()
    edge_irreps = node_feats_irreps  # default

    print(f"  node_attrs_irreps: {node_attrs_irreps}")
    print(f"  node_feats_irreps: {node_feats_irreps}")
    print(f"  edge_attrs_irreps: {edge_attrs_irreps}")
    print(f"  edge_feats_irreps: {edge_feats_irreps}")
    print(f"  target_irreps: {target_irreps}")
    print(f"  hidden_irreps: {hidden_irreps}")
    print(f"  edge_irreps: {edge_irreps}")

    # Compute avg_num_neighbors
    avg_num_neighbors = 8.0  # typical value

    torch.manual_seed(SEED)

    # Create InteractionBlock
    interaction = RealAgnosticResidualInteractionBlock(
        node_attrs_irreps=node_attrs_irreps,
        node_feats_irreps=node_feats_irreps,
        edge_attrs_irreps=edge_attrs_irreps,
        edge_feats_irreps=edge_feats_irreps,
        target_irreps=target_irreps,
        hidden_irreps=hidden_irreps,
        avg_num_neighbors=avg_num_neighbors,
        edge_irreps=edge_irreps,
        radial_MLP=radial_MLP,
    ).double().to(DEVICE)

    # Create ProductBasisBlock
    product = EquivariantProductBasisBlock(
        node_feats_irreps=target_irreps,
        target_irreps=hidden_irreps,
        correlation=correlation,
        num_elements=num_elements,
    ).double().to(DEVICE)

    # Generate test data
    n_nodes = 5
    n_edges = 12

    node_attrs = torch.zeros(n_nodes, num_elements, dtype=torch.float64, device=DEVICE)
    for i in range(n_nodes):
        node_attrs[i, i % num_elements] = 1.0

    node_feats = torch.randn(n_nodes, node_feats_irreps.dim, dtype=torch.float64, device=DEVICE)
    edge_attrs = torch.randn(n_edges, edge_attrs_irreps.dim, dtype=torch.float64, device=DEVICE)

    edge_index = torch.zeros(2, n_edges, dtype=torch.long, device=DEVICE)
    edge_index[0] = torch.randint(0, n_nodes, (n_edges,))
    edge_index[1] = torch.randint(0, n_nodes, (n_edges,))

    # Edge features from radial embedding
    bessel = BesselBasis(r_max=r_max, num_basis=num_bessel).double().to(DEVICE)
    cutoff_fn = PolynomialCutoff(r_max=r_max, p=p).double().to(DEVICE)
    edge_lengths = torch.rand(n_edges, 1, dtype=torch.float64, device=DEVICE) * r_max * 0.9 + 0.1

    with torch.no_grad():
        bessel_out = bessel(edge_lengths)
        cutoff_out = cutoff_fn(edge_lengths)
        edge_feats = bessel_out * cutoff_out

    # Forward pass with intermediate results
    with torch.no_grad():
        # Step 1: skip connection
        sc = interaction.skip_tp(node_feats, node_attrs)

        # Step 2: linear_up
        node_feats_up = interaction.linear_up(node_feats)

        # Step 3: tp_weights
        tp_weights = interaction.conv_tp_weights(edge_feats)

        # Step 4: conv_tp
        sender_feats = node_feats_up[edge_index[0]]
        mji = interaction.conv_tp(sender_feats, edge_attrs, tp_weights)

        # Step 5: scatter
        message = scatter_sum(src=mji, index=edge_index[1], dim=0, dim_size=n_nodes)

        # Step 6: linear + avg_num_neighbors
        message_linear = interaction.linear(message)
        message_normed = message_linear / avg_num_neighbors

        # Step 7: reshape
        message_3d = interaction.reshape(message_normed)

        # Full interaction forward
        interaction_out, sc_out = interaction(
            node_attrs=node_attrs,
            node_feats=node_feats,
            edge_attrs=edge_attrs,
            edge_feats=edge_feats,
            edge_index=edge_index,
        )

        # Product basis
        product_out = product(
            node_feats=interaction_out,
            sc=sc_out,
            node_attrs=node_attrs,
        )

    # Save everything
    data = {
        # Input data
        'node_attrs': node_attrs.cpu().numpy(),
        'node_feats': node_feats.cpu().numpy(),
        'edge_attrs': edge_attrs.cpu().numpy(),
        'edge_feats': edge_feats.cpu().numpy(),
        'edge_index': edge_index.cpu().numpy(),
        'edge_lengths': edge_lengths.cpu().numpy(),

        # Intermediate results
        'sc': sc.cpu().numpy(),
        'node_feats_up': node_feats_up.cpu().numpy(),
        'tp_weights': tp_weights.cpu().numpy(),
        'mji': mji.cpu().numpy(),
        'message': message.cpu().numpy(),
        'message_linear': message_linear.cpu().numpy(),
        'message_normed': message_normed.cpu().numpy(),
        'message_3d': message_3d.cpu().numpy(),
        'interaction_out': interaction_out.cpu().numpy(),
        'sc_out': sc_out.cpu().numpy(),
        'product_out': product_out.cpu().numpy(),

        # Configuration
        'r_max': np.array(r_max),
        'num_bessel': np.array(num_bessel),
        'p': np.array(p),
        'radial_MLP': np.array(radial_MLP),
        'avg_num_neighbors': np.array(avg_num_neighbors),
        'correlation': np.array(correlation),
        'num_elements': np.array(num_elements),
        'n_nodes': np.array(n_nodes),
        'n_edges': np.array(n_edges),

        # Irreps strings
        'node_attrs_irreps_str': np.array(str(node_attrs_irreps)),
        'node_feats_irreps_str': np.array(str(node_feats_irreps)),
        'edge_attrs_irreps_str': np.array(str(edge_attrs_irreps)),
        'edge_feats_irreps_str': np.array(str(edge_feats_irreps)),
        'target_irreps_str': np.array(str(target_irreps)),
        'hidden_irreps_str': np.array(str(hidden_irreps)),
        'edge_irreps_str': np.array(str(edge_irreps)),
        'irreps_mid_str': np.array(str(interaction.irreps_out)),
    }

    # Save linear_up weights
    save_linear_weights('linear_up', interaction.linear_up, data)

    # Save conv_tp info
    data['conv_tp_weight_numel'] = np.array(interaction.conv_tp.weight_numel)
    data['conv_tp_n_instructions'] = np.array(len(interaction.conv_tp.instructions))
    for idx, instr in enumerate(interaction.conv_tp.instructions):
        data[f'conv_tp_instr_{idx}_i_in1'] = np.array(instr.i_in1)
        data[f'conv_tp_instr_{idx}_i_in2'] = np.array(instr.i_in2)
        data[f'conv_tp_instr_{idx}_i_out'] = np.array(instr.i_out)
        data[f'conv_tp_instr_{idx}_path_shape'] = np.array(list(instr.path_shape))
        l1 = interaction.conv_tp.irreps_in1[instr.i_in1].ir.l
        l2 = interaction.conv_tp.irreps_in2[instr.i_in2].ir.l
        L = interaction.conv_tp.irreps_out[instr.i_out].ir.l
        data[f'conv_tp_instr_{idx}_l1'] = np.array(l1)
        data[f'conv_tp_instr_{idx}_l2'] = np.array(l2)
        data[f'conv_tp_instr_{idx}_L'] = np.array(L)
        from e3nn.o3 import wigner_3j
        w3j = wigner_3j(l1, l2, L).double().numpy().astype(np.float64)
        data[f'conv_tp_instr_{idx}_cg'] = w3j

    # Save conv_tp_weights (FC-Net)
    save_fc_net_weights('conv_tp_weights', interaction.conv_tp_weights, data)

    # Save linear (post-linear) weights
    save_linear_weights('post_linear', interaction.linear, data)

    # Save skip_tp weights
    save_fc_tp_weights('skip_tp', interaction.skip_tp, data)

    # Save SC weights
    save_sc_weights('sc', product.symmetric_contractions, data,
                    correlation=correlation, num_elements=num_elements)

    # Save product linear weights
    save_linear_weights('product_linear', product.linear, data)

    path = os.path.join(OUT_DIR, 'interaction.npz')
    np.savez_compressed(path, **data)
    print(f"\n  Saved: {path}")
    print(f"  interaction_out shape: {interaction_out.shape}")
    print(f"  sc_out shape: {sc_out.shape}")
    print(f"  product_out shape: {product_out.shape}")

    # Verify
    print(f"\n  Verification:")
    print(f"    interaction_out matches message_3d: {torch.allclose(interaction_out, message_3d)}")
    print(f"    sc_out matches sc: {torch.allclose(sc_out, sc)}")

    print("\n" + "=" * 60)
    print(" Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
