"""
Generate Radial Pipeline + TP Weight Generation Reference Data
===============================================================

Covers:
  Level 1: BesselBasis
  Level 2: PolynomialCutoff
  Level 3: RadialEmbeddingBlock (Bessel * Cutoff)
  Level 4: FullyConnectedNet (radial MLP) → tp_weights
  Level 5: FC-TP message (conv_tp with tp_weights)

Run with: conda run -n mace python tf_mace/gen_radial_data.py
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
from mace.modules.blocks import RadialEmbeddingBlock

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

torch.set_default_dtype(torch.float64)


def gen_bessel_and_cutoff():
    """Level 1-2: BesselBasis + PolynomialCutoff"""
    print("\n=== BesselBasis + PolynomialCutoff ===")
    r_max = 5.0
    num_basis = 8
    p = 6

    torch.manual_seed(SEED)
    bessel = BesselBasis(r_max=r_max, num_basis=num_basis).double().to(DEVICE)
    cutoff = PolynomialCutoff(r_max=r_max, p=p).double().to(DEVICE)

    # Edge lengths: cover r≈0, normal, near cutoff, beyond cutoff
    edge_lengths = torch.tensor([
        1e-8, 1e-6, 1e-4, 0.01,
        0.5, 1.0, 2.0, 3.0, 4.5,
        r_max - 1e-6, r_max - 1e-8, r_max, r_max + 1e-6, r_max + 0.1, 10.0
    ], dtype=torch.float64, device=DEVICE).unsqueeze(-1)  # [n_edges, 1]

    with torch.no_grad():
        bessel_out = bessel(edge_lengths)
        cutoff_out = cutoff(edge_lengths)
        radial_out = bessel_out * cutoff_out

    # Save parameters
    data = {
        'edge_lengths': edge_lengths.cpu().numpy(),
        'bessel_out': bessel_out.cpu().numpy(),
        'cutoff_out': cutoff_out.cpu().numpy(),
        'radial_out': radial_out.cpu().numpy(),
        'r_max': np.array(r_max),
        'num_basis': np.array(num_basis),
        'p': np.array(p),
        'bessel_weights': bessel.bessel_weights.cpu().numpy(),
        'bessel_prefactor': bessel.prefactor.cpu().numpy(),
    }
    path = os.path.join(OUT_DIR, 'radial_bessel_cutoff.npz')
    np.savez_compressed(path, **data)
    print(f"  Saved: {path}")
    print(f"  bessel_out shape: {bessel_out.shape}")
    print(f"  cutoff_out shape: {cutoff_out.shape}")

    # Verify r=0 handling
    r_near_zero = edge_lengths[0]  # 1e-8
    b_near_zero = bessel(r_near_zero.unsqueeze(0))
    print(f"  Bessel at r=1e-8: {b_near_zero[0, :3].cpu().numpy()}")
    # sin(kr)/r → k as r→0, so bessel should give prefactor * k

    # Verify cutoff beyond r_max
    r_beyond = edge_lengths[-1]  # 10.0
    c_beyond = cutoff(r_beyond.unsqueeze(0))
    print(f"  Cutoff at r=10.0: {c_beyond.item()} (should be 0)")


def gen_fc_net():
    """Level 4: FullyConnectedNet (radial MLP)"""
    print("\n=== FullyConnectedNet (Radial MLP) ===")

    # Typical MACE config: [num_basis_irreps, 64, 64, 64, weight_numel]
    # For testing, use smaller sizes
    hs = [8, 16, 16, 32]
    act = torch.nn.functional.silu

    torch.manual_seed(SEED)
    fc_net = e3nn_nn.FullyConnectedNet(hs, act).double().to(DEVICE)

    # Generate input
    n_edges = 15
    x = torch.randn(n_edges, hs[0], dtype=torch.float64, device=DEVICE)

    with torch.no_grad():
        y = fc_net(x)

    # Extract weights from each layer
    layer_weights = {}
    for i in range(len(hs) - 1):
        layer = getattr(fc_net, f'layer{i}')
        layer_weights[f'layer{i}_weight'] = layer.weight.data.cpu().numpy()
        layer_weights[f'layer{i}_h_in'] = np.array(layer.h_in)
        layer_weights[f'layer{i}_h_out'] = np.array(layer.h_out)
        layer_weights[f'layer{i}_var_in'] = np.array(layer.var_in)
        layer_weights[f'layer{i}_var_out'] = np.array(layer.var_out)
        layer_weights[f'layer{i}_has_act'] = np.array(layer.act is not None)

    data = {
        'x_input': x.cpu().numpy(),
        'y_output': y.cpu().numpy(),
        'hs': np.array(hs),
        **layer_weights,
    }
    # Also save normalize2mom constant for silu
    from e3nn.math import normalize2mom
    norm_silu = normalize2mom(torch.nn.functional.silu)
    data['silu_normalize2mom_cst'] = np.array(norm_silu.cst)
    data['silu_normalize2mom_is_id'] = np.array(norm_silu._is_id)
    print(f"  silu normalize2mom cst: {norm_silu.cst}")

    path = os.path.join(OUT_DIR, 'radial_fc_net.npz')
    np.savez_compressed(path, **data)
    print(f"  Saved: {path}")
    print(f"  Input shape: {x.shape}, Output shape: {y.shape}")
    print(f"  hs: {hs}")

    # Also verify effective weight computation
    for i in range(len(hs) - 1):
        layer = getattr(fc_net, f'layer{i}')
        w = layer.weight.data
        if layer.act is not None:
            w_eff = w / (layer.h_in * layer.var_in) ** 0.5
        else:
            w_eff = w / (layer.h_in * layer.var_in / layer.var_out) ** 0.5
        print(f"  Layer {i}: weight shape={w.shape}, w_eff range=[{w_eff.min():.4f}, {w_eff.max():.4f}]")


def gen_tp_weights_pipeline():
    """Level 5: Full pipeline edge_feats → tp_weights → FC-TP message"""
    print("\n=== TP Weights Pipeline ===")

    r_max = 5.0
    num_bessel = 8
    p = 6

    # MACE-style irreps for a small model
    node_feats_irreps = o3.Irreps("4x0e+4x1o+4x2e")
    edge_attrs_irreps = o3.Irreps("0e+1o+2e")  # spherical harmonics
    target_irreps = o3.Irreps("4x0e+4x1o+4x2e")
    edge_irreps = o3.Irreps("4x0e+4x1o+4x2e")

    # edge_feats_irreps: num_bessel copies of 0e
    edge_feats_irreps = o3.Irreps(f"{num_bessel}x0e")

    torch.manual_seed(SEED)

    # Create components
    bessel = BesselBasis(r_max=r_max, num_basis=num_bessel).double().to(DEVICE)
    cutoff_fn = PolynomialCutoff(r_max=r_max, p=p).double().to(DEVICE)

    # TP for conv
    from mace.modules.irreps_tools import tp_out_irreps_with_instructions
    irreps_mid, instructions = tp_out_irreps_with_instructions(
        edge_irreps, edge_attrs_irreps, target_irreps
    )

    from e3nn.o3 import TensorProduct
    conv_tp = TensorProduct(
        edge_irreps,
        edge_attrs_irreps,
        irreps_mid,
        instructions=instructions,
        shared_weights=False,
        internal_weights=False,
    ).double().to(DEVICE)

    # FC-Net for tp_weights
    input_dim = edge_feats_irreps.num_irreps  # = num_bessel (each 0e is one irrep)
    radial_MLP = [64, 64, 64]
    fc_net = e3nn_nn.FullyConnectedNet(
        [input_dim] + radial_MLP + [conv_tp.weight_numel],
        torch.nn.functional.silu,
    ).double().to(DEVICE)

    print(f"  edge_feats_irreps: {edge_feats_irreps}")
    print(f"  edge_feats_irreps.num_irreps: {edge_feats_irreps.num_irreps}")
    print(f"  conv_tp.weight_numel: {conv_tp.weight_numel}")
    print(f"  fc_net hs: {[input_dim] + radial_MLP + [conv_tp.weight_numel]}")

    # Generate test data
    n_nodes = 5
    n_edges = 12

    edge_lengths = torch.rand(n_edges, 1, dtype=torch.float64, device=DEVICE) * r_max * 0.9 + 0.1
    edge_attrs = torch.randn(n_edges, edge_attrs_irreps.dim, dtype=torch.float64, device=DEVICE)
    node_feats = torch.randn(n_nodes, edge_irreps.dim, dtype=torch.float64, device=DEVICE)

    # Edge index
    edge_index = torch.zeros(2, n_edges, dtype=torch.long, device=DEVICE)
    edge_index[0] = torch.randint(0, n_nodes, (n_edges,))  # senders
    edge_index[1] = torch.randint(0, n_nodes, (n_edges,))  # receivers

    with torch.no_grad():
        # Step 1: Bessel + cutoff
        bessel_out = bessel(edge_lengths)
        cutoff_out = cutoff_fn(edge_lengths)
        edge_feats = bessel_out * cutoff_out  # [n_edges, num_basis]

        # Step 2: tp_weights from FC-Net
        tp_weights = fc_net(edge_feats)  # [n_edges, weight_numel]

        # Step 3: FC-TP message
        sender_feats = node_feats[edge_index[0]]  # [n_edges, edge_irreps.dim]
        mji = conv_tp(sender_feats, edge_attrs, tp_weights)  # [n_edges, irreps_mid.dim]

    # Save everything
    data = {
        'edge_lengths': edge_lengths.cpu().numpy(),
        'edge_attrs': edge_attrs.cpu().numpy(),
        'node_feats': node_feats.cpu().numpy(),
        'edge_index': edge_index.cpu().numpy(),
        'bessel_out': bessel_out.cpu().numpy(),
        'cutoff_out': cutoff_out.cpu().numpy(),
        'edge_feats': edge_feats.cpu().numpy(),
        'tp_weights': tp_weights.cpu().numpy(),
        'mji': mji.cpu().numpy(),
        'r_max': np.array(r_max),
        'num_bessel': np.array(num_bessel),
        'p': np.array(p),
        'n_nodes': np.array(n_nodes),
        'n_edges': np.array(n_edges),
        'node_feats_irreps_str': np.array(str(node_feats_irreps)),
        'edge_attrs_irreps_str': np.array(str(edge_attrs_irreps)),
        'target_irreps_str': np.array(str(target_irreps)),
        'edge_irreps_str': np.array(str(edge_irreps)),
        'edge_feats_irreps_str': np.array(str(edge_feats_irreps)),
        'irreps_mid_str': np.array(str(irreps_mid)),
        'radial_MLP': np.array(radial_MLP),
        'conv_tp_weight_numel': np.array(conv_tp.weight_numel),
    }

    # Save FC-Net layer weights
    for i in range(len(fc_net.hs) - 1):
        layer = getattr(fc_net, f'layer{i}')
        data[f'fc_layer{i}_weight'] = layer.weight.data.cpu().numpy()
        data[f'fc_layer{i}_h_in'] = np.array(layer.h_in)
        data[f'fc_layer{i}_h_out'] = np.array(layer.h_out)
        data[f'fc_layer{i}_var_in'] = np.array(layer.var_in)
        data[f'fc_layer{i}_var_out'] = np.array(layer.var_out)
        data[f'fc_layer{i}_has_act'] = np.array(layer.act is not None)

    # Save normalize2mom constant
    from e3nn.math import normalize2mom
    norm_silu = normalize2mom(torch.nn.functional.silu)
    data['silu_normalize2mom_cst'] = np.array(norm_silu.cst)
    data['silu_normalize2mom_is_id'] = np.array(norm_silu._is_id)

    # Save conv_tp instructions and weights info
    # conv_tp has no internal weights (they come from tp_weights)
    # But we need the instructions for TF FC-TP
    instr_list = []
    for instr in conv_tp.instructions:
        instr_list.append({
            'i_in1': instr.i_in1,
            'i_in2': instr.i_in2,
            'i_out': instr.i_out,
            'path_shape': list(instr.path_shape),
            'has_weight': instr.has_weight,
        })
    data['n_instructions'] = np.array(len(instr_list))
    for idx, instr in enumerate(instr_list):
        data[f'instr_{idx}_i_in1'] = np.array(instr['i_in1'])
        data[f'instr_{idx}_i_in2'] = np.array(instr['i_in2'])
        data[f'instr_{idx}_i_out'] = np.array(instr['i_out'])
        data[f'instr_{idx}_path_shape'] = np.array(instr['path_shape'])
        data[f'instr_{idx}_has_weight'] = np.array(instr['has_weight'])

    # Save CG coefficients for each instruction (needed for TF TP computation)
    # Also save irreps l information for each input/output irrep
    from e3nn.o3 import wigner_3j
    for idx, instr in enumerate(conv_tp.instructions):
        i1 = instr.i_in1
        i2 = instr.i_in2
        io = instr.i_out
        l1 = conv_tp.irreps_in1[i1].ir.l
        l2 = conv_tp.irreps_in2[i2].ir.l
        L = conv_tp.irreps_out[io].ir.l
        data[f'instr_{idx}_l1'] = np.array(l1)
        data[f'instr_{idx}_l2'] = np.array(l2)
        data[f'instr_{idx}_L'] = np.array(L)
        # Save CG (wigner_3j) in float64
        w3j = wigner_3j(l1, l2, L).double().numpy().astype(np.float64)
        data[f'instr_{idx}_cg'] = w3j

    # Save irreps l/mul info for in1, in2, out
    for name, irreps_obj in [('in1', conv_tp.irreps_in1), ('in2', conv_tp.irreps_in2), ('out', conv_tp.irreps_out)]:
        ls = [ir.l for _, ir in irreps_obj]
        muls = [mul for mul, _ in irreps_obj]
        dims = [ir.dim for _, ir in irreps_obj]
        data[f'irreps_{name}_ls'] = np.array(ls)
        data[f'irreps_{name}_muls'] = np.array(muls)
        data[f'irreps_{name}_dims'] = np.array(dims)

    path = os.path.join(OUT_DIR, 'radial_pipeline.npz')
    np.savez_compressed(path, **data)
    print(f"  Saved: {path}")
    print(f"  edge_feats shape: {edge_feats.shape}")
    print(f"  tp_weights shape: {tp_weights.shape}")
    print(f"  mji shape: {mji.shape}")


def main():
    print("=" * 60)
    print(" Radial Pipeline Reference Data Generation")
    print("=" * 60)

    gen_bessel_and_cutoff()
    gen_fc_net()
    gen_tp_weights_pipeline()

    print("\n" + "=" * 60)
    print(" Done!")
    print("=" * 60)


if __name__ == "__main__":
    main()
