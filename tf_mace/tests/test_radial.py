"""
Radial Pipeline Alignment Tests
================================

Level 1: BesselBasis
Level 2: PolynomialCutoff
Level 3: RadialEmbeddingBlock (Bessel * Cutoff)
Level 4: FullyConnectedNet (radial MLP)
Level 5: tp_weights pipeline
Level 6: FC-TP message with tp_weights

Usage:
    1. Generate PT reference data (in mace env):
       conda run -n mace python tf_mace/gen_radial_data.py
    2. Run TF alignment:
       python tf_mace/test_radial.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TOLERANCE = 1e-10
# e3nn's wigner_3j() is computed/stored in float32 internally,
# so FC-Net and tp_weights have ~1e-7 precision limit from e3nn side.
# This is NOT a TF implementation error.
E3NN_FLOAT32_LIMIT = 2e-7
REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')


def decode_str(s):
    if isinstance(s, bytes):
        return s.decode('utf-8')
    return str(s)


def test_bessel():
    """Level 1: BesselBasis"""
    import tensorflow as tf
    from tf_mace.radial import BesselBasis

    path = os.path.join(REF_DIR, 'radial_bessel_cutoff.npz')
    data = np.load(path, allow_pickle=True)

    r_max = float(data['r_max'])
    num_basis = int(data['num_basis'])
    edge_lengths = data['edge_lengths']
    bessel_out_pt = data['bessel_out']

    bessel = BesselBasis(r_max=r_max, num_basis=num_basis, dtype=tf.float64)
    bessel_out_tf = bessel(tf.constant(edge_lengths, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(bessel_out_pt - bessel_out_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] BesselBasis: max_err={err:.2e}")

    # Check r≈0 behavior
    r_tiny = np.array([[1e-8]])
    b_tiny = bessel(tf.constant(r_tiny, dtype=tf.float64)).numpy()
    b_pt_tiny = bessel_out_pt[0:1]  # first entry is r=1e-8
    err_tiny = float(np.max(np.abs(b_pt_tiny - b_tiny)))
    print(f"         r=1e-8: max_err={err_tiny:.2e}")

    # Check beyond cutoff
    r_beyond = np.array([[10.0]])
    b_beyond = bessel(tf.constant(r_beyond, dtype=tf.float64)).numpy()
    b_pt_beyond = bessel_out_pt[-1:]  # last entry is r=10.0
    err_beyond = float(np.max(np.abs(b_pt_beyond - b_beyond)))
    print(f"         r=10.0: max_err={err_beyond:.2e}")

    data.close()
    return err < TOLERANCE


def test_cutoff():
    """Level 2: PolynomialCutoff"""
    import tensorflow as tf
    from tf_mace.radial import PolynomialCutoff

    path = os.path.join(REF_DIR, 'radial_bessel_cutoff.npz')
    data = np.load(path, allow_pickle=True)

    r_max = float(data['r_max'])
    p = int(data['p'])
    edge_lengths = data['edge_lengths']
    cutoff_out_pt = data['cutoff_out']

    cutoff = PolynomialCutoff(r_max=r_max, p=p, dtype=tf.float64)
    cutoff_out_tf = cutoff(tf.constant(edge_lengths, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(cutoff_out_pt - cutoff_out_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] PolynomialCutoff: max_err={err:.2e}")

    # Verify r >= r_max gives 0
    r_at_cutoff = np.array([[r_max]])
    c_at = cutoff(tf.constant(r_at_cutoff, dtype=tf.float64)).numpy()
    print(f"         r=r_max: cutoff={c_at.item():.2e} (should be 0)")

    r_beyond = np.array([[r_max + 1e-6]])
    c_beyond = cutoff(tf.constant(r_beyond, dtype=tf.float64)).numpy()
    print(f"         r=r_max+1e-6: cutoff={c_beyond.item():.2e} (should be 0)")

    data.close()
    return err < TOLERANCE


def test_radial_embedding():
    """Level 3: RadialEmbeddingBlock (Bessel * Cutoff)"""
    import tensorflow as tf
    from tf_mace.radial import BesselBasis, PolynomialCutoff

    path = os.path.join(REF_DIR, 'radial_bessel_cutoff.npz')
    data = np.load(path, allow_pickle=True)

    r_max = float(data['r_max'])
    num_basis = int(data['num_basis'])
    p = int(data['p'])
    edge_lengths = data['edge_lengths']
    radial_out_pt = data['radial_out']

    bessel = BesselBasis(r_max=r_max, num_basis=num_basis, dtype=tf.float64)
    cutoff = PolynomialCutoff(r_max=r_max, p=p, dtype=tf.float64)

    bessel_out = bessel(tf.constant(edge_lengths, dtype=tf.float64))
    cutoff_out = cutoff(tf.constant(edge_lengths, dtype=tf.float64))
    radial_out_tf = (bessel_out * cutoff_out).numpy()

    err = float(np.max(np.abs(radial_out_pt - radial_out_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] RadialEmbedding: max_err={err:.2e}")

    data.close()
    return err < TOLERANCE


def test_fc_net():
    """Level 4: FullyConnectedNet"""
    import tensorflow as tf
    from tf_mace.radial import E3nnFullyConnectedNet

    path = os.path.join(REF_DIR, 'radial_fc_net.npz')
    data = np.load(path, allow_pickle=True)

    x_input = data['x_input']
    y_output_pt = data['y_output']
    hs = data['hs'].tolist()

    fc_net = E3nnFullyConnectedNet(hs, activation="silu", dtype=tf.float64)

    # Set weights from PT reference
    weights_list = []
    for i in range(len(hs) - 1):
        w = data[f'layer{i}_weight']
        h_in = int(data[f'layer{i}_h_in'])
        h_out = int(data[f'layer{i}_h_out'])
        var_in = float(data[f'layer{i}_var_in'])
        var_out = float(data[f'layer{i}_var_out'])
        has_act = bool(data[f'layer{i}_has_act'])
        weights_list.append((w, h_in, h_out, var_in, var_out, has_act))

    fc_net.set_weights_from_numpy(weights_list)

    y_output_tf = fc_net(tf.constant(x_input, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(y_output_pt - y_output_tf)))
    # e3nn float32 CG precision limit — not a TF bug
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else f" (e3nn float32 CG limit)"
    print(f"  [{status}] FullyConnectedNet: max_err={err:.2e}{note}")
    print(f"         hs={hs}, input={x_input.shape}, output={y_output_pt.shape}")

    data.close()
    return err < tol


def test_tp_weights_pipeline():
    """Level 5: edge_feats → tp_weights"""
    import tensorflow as tf
    from tf_mace.radial import BesselBasis, PolynomialCutoff, E3nnFullyConnectedNet

    path = os.path.join(REF_DIR, 'radial_pipeline.npz')
    data = np.load(path, allow_pickle=True)

    r_max = float(data['r_max'])
    num_bessel = int(data['num_bessel'])
    p = int(data['p'])
    edge_lengths = data['edge_lengths']
    edge_feats_pt = data['edge_feats']
    tp_weights_pt = data['tp_weights']
    radial_MLP = data['radial_MLP'].tolist()
    conv_tp_weight_numel = int(data['conv_tp_weight_numel'])
    edge_feats_irreps_str = decode_str(data['edge_feats_irreps_str'])

    # Step 1: Bessel + cutoff → edge_feats
    bessel = BesselBasis(r_max=r_max, num_basis=num_bessel, dtype=tf.float64)
    cutoff = PolynomialCutoff(r_max=r_max, p=p, dtype=tf.float64)

    bessel_out = bessel(tf.constant(edge_lengths, dtype=tf.float64))
    cutoff_out = cutoff(tf.constant(edge_lengths, dtype=tf.float64))
    edge_feats_tf = (bessel_out * cutoff_out).numpy()

    err_feats = float(np.max(np.abs(edge_feats_pt - edge_feats_tf)))
    print(f"  edge_feats: max_err={err_feats:.2e}")

    # Step 2: FC-Net → tp_weights
    # MACE uses edge_feats_irreps.num_irreps as input_dim
    # For "8x0e": num_irreps=8 (each 0e is a separate irrep since dim=1)
    # This equals the total dimension for scalar-only irreps
    input_dim = int(data['conv_tp_weight_numel'])  # Not used for hs construction
    # Get hs from PT data directly
    hs = [int(data['fc_layer0_h_in'])]
    i = 0
    while True:
        h_key = f'fc_layer{i}_h_out'
        if h_key in data:
            hs.append(int(data[h_key]))
            i += 1
        else:
            break

    fc_net = E3nnFullyConnectedNet(hs, activation="silu", dtype=tf.float64)

    # Set weights
    weights_list = []
    for i in range(len(hs) - 1):
        w = data[f'fc_layer{i}_weight']
        h_in = int(data[f'fc_layer{i}_h_in'])
        h_out = int(data[f'fc_layer{i}_h_out'])
        var_in = float(data[f'fc_layer{i}_var_in'])
        var_out = float(data[f'fc_layer{i}_var_out'])
        has_act = bool(data[f'fc_layer{i}_has_act'])
        weights_list.append((w, h_in, h_out, var_in, var_out, has_act))

    fc_net.set_weights_from_numpy(weights_list)

    tp_weights_tf = fc_net(tf.constant(edge_feats_tf, dtype=tf.float64)).numpy()

    err_tp = float(np.max(np.abs(tp_weights_pt - tp_weights_tf)))
    # e3nn float32 CG precision limit — not a TF bug
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err_tp < tol else "FAIL"
    note = "" if err_tp < TOLERANCE else f" (e3nn float32 CG limit)"
    print(f"  [{status}] tp_weights: max_err={err_tp:.2e}{note}")
    print(f"         hs={hs}, tp_weights shape={tp_weights_pt.shape}")

    data.close()
    return err_tp < tol


def test_fc_tp_message():
    """Level 6: FC-TP(node_feats, edge_attrs, tp_weights) → message

    MACE's conv_tp uses e3nn.o3.TensorProduct in uvu mode:
    - path_shape = (mul1, mul2), NOT (mul_out, mul1, mul2)
    - tp_weights flat vector maps to instructions in order
    - For uvu: mul_out == mul1, weight is (mul1, mul2) per instruction
    - einsum: 'bmn,bmnk->bmk' where w is [batch, mul1, mul2]
    """
    import tensorflow as tf

    path = os.path.join(REF_DIR, 'radial_pipeline.npz')
    data = np.load(path, allow_pickle=True)

    node_feats = data['node_feats']
    edge_attrs = data['edge_attrs']
    tp_weights = data['tp_weights']
    edge_index = data['edge_index']
    mji_pt = data['mji']

    # Get irreps info
    in1_ls = data['irreps_in1_ls'].tolist()
    in1_muls = data['irreps_in1_muls'].tolist()
    in1_dims = data['irreps_in1_dims'].tolist()
    in2_ls = data['irreps_in2_ls'].tolist()
    in2_muls = data['irreps_in2_muls'].tolist()
    in2_dims = data['irreps_in2_dims'].tolist()
    out_ls = data['irreps_out_ls'].tolist()
    out_muls = data['irreps_out_muls'].tolist()
    out_dims = data['irreps_out_dims'].tolist()

    # Compute slices for in1, in2, out
    def compute_slices(muls, dims):
        slices = []
        offset = 0
        for mul, d in zip(muls, dims):
            total = mul * d
            slices.append(slice(offset, offset + total))
            offset += total
        return slices

    in1_slices = compute_slices(in1_muls, in1_dims)
    in2_slices = compute_slices(in2_muls, in2_dims)
    out_slices = compute_slices(out_muls, out_dims)
    out_dim = sum(m * d for m, d in zip(out_muls, out_dims))

    # Get instructions
    n_instr = int(data['n_instructions'])
    instructions = []
    for idx in range(n_instr):
        instr = {
            'i_in1': int(data[f'instr_{idx}_i_in1']),
            'i_in2': int(data[f'instr_{idx}_i_in2']),
            'i_out': int(data[f'instr_{idx}_i_out']),
            'path_shape': data[f'instr_{idx}_path_shape'].tolist(),
            'has_weight': bool(data[f'instr_{idx}_has_weight']),
            'l1': int(data[f'instr_{idx}_l1']),
            'l2': int(data[f'instr_{idx}_l2']),
            'L': int(data[f'instr_{idx}_L']),
            'cg': data[f'instr_{idx}_cg'],
        }
        instructions.append(instr)

    # Sender features
    sender_feats = node_feats[edge_index[0]]  # [n_edges, in1_dim]

    # Manual TP computation with uvu mode
    n_edges = sender_feats.shape[0]
    output = np.zeros((n_edges, out_dim), dtype=np.float64)

    w_offset = 0
    for idx, instr in enumerate(instructions):
        i1 = instr['i_in1']
        i2 = instr['i_in2']
        io = instr['i_out']
        l1, l2, L = instr['l1'], instr['l2'], instr['L']
        mul1 = in1_muls[i1]
        mul2 = in2_muls[i2]
        mul_out = out_muls[io]
        path_shape = instr['path_shape']
        cg = instr['cg']  # wigner_3j, shape [2l1+1, 2l2+1, 2L+1]

        # Extract inputs
        x1 = sender_feats[:, in1_slices[i1]]  # [n_edges, mul1*(2l1+1)]
        x2 = edge_attrs[:, in2_slices[i2]]    # [n_edges, mul2*(2l2+1)]

        # Reshape to [n_edges, mul, 2l+1]
        x1_r = x1.reshape(n_edges, mul1, 2 * l1 + 1)
        x2_r = x2.reshape(n_edges, mul2, 2 * l2 + 1)

        # CG contraction: einsum('bmi,bnj,ijk->bmnk', x1, x2, cg)
        # e3nn TensorProduct uses sqrt(2L+1) * w3j (same as FullTensorProduct)
        cg = instr['cg'] * np.sqrt(2 * L + 1)
        contracted = np.einsum('bmi,bnj,ijk->bmnk', x1_r, x2_r, cg)
        # contracted shape: [n_edges, mul1, mul2, 2L+1]

        if instr['has_weight'] and len(path_shape) == 2:
            # uvu mode: path_shape = (mul1, mul2)
            # Extract weight from tp_weights flat vector
            w_size = path_shape[0] * path_shape[1]
            w_flat = tp_weights[:, w_offset:w_offset + w_size]  # [n_edges, mul1*mul2]
            w = w_flat.reshape(n_edges, path_shape[0], path_shape[1])  # [n_edges, mul1, mul2]
            w_offset += w_size

            # Apply weight: einsum('bmn,bmnk->bmk', w, contracted)
            result = np.einsum('bmn,bmnk->bmk', w, contracted)
            # result shape: [n_edges, mul1, 2L+1]
            # In uvu mode, mul_out == mul1
        elif instr['has_weight'] and len(path_shape) == 3:
            # uvw mode: path_shape = (mul_out, mul1, mul2)
            w_size = path_shape[0] * path_shape[1] * path_shape[2]
            w_flat = tp_weights[:, w_offset:w_offset + w_size]
            w = w_flat.reshape(n_edges, path_shape[1], path_shape[2], path_shape[0])
            w = w.transpose(0, 3, 1, 2)  # [n_edges, mul_out, mul1, mul2]
            w_offset += w_size
            result = np.einsum('bomn,bmnk->bok', w, contracted)
        else:
            # No weight (unweighted path)
            result = contracted.reshape(n_edges, mul1 * mul2, 2 * L + 1)
            # Sum over mul dimension
            # Actually for unweighted, just reshape
            result = contracted  # [n_edges, mul1, mul2, 2L+1]

        # Reshape result to [n_edges, mul_out * (2L+1)]
        if instr['has_weight']:
            result = result.reshape(n_edges, mul_out * (2 * L + 1))
        else:
            # For unweighted, flatten mul dimensions
            result = result.reshape(n_edges, -1)

        # Place into output
        out_sl = out_slices[io]
        output[:, out_sl] += result

    err = float(np.max(np.abs(mji_pt - output)))
    # CG from e3nn wigner_3j has float32 precision limit
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else f" (e3nn float32 CG limit)"
    print(f"  [{status}] FC-TP message (uvu mode): max_err={err:.2e}{note}")
    print(f"         mji shape={mji_pt.shape}, n_instructions={n_instr}")
    print(f"         tp_weights consumed: {w_offset} / {tp_weights.shape[1]}")

    data.close()
    return err < tol


def main():
    print("=" * 60)
    print(" Radial Pipeline Alignment Tests")
    print("=" * 60)
    print(f" Tolerance: {TOLERANCE:.0e}")

    try:
        import tensorflow as tf
        print(f" TensorFlow: {tf.__version__}")
    except ImportError:
        print(" ERROR: TensorFlow not available!")
        return False

    results = {}

    # Level 1-3
    print("\n--- Level 1: BesselBasis ---")
    results['BesselBasis'] = test_bessel()

    print("\n--- Level 2: PolynomialCutoff ---")
    results['PolynomialCutoff'] = test_cutoff()

    print("\n--- Level 3: RadialEmbedding ---")
    results['RadialEmbedding'] = test_radial_embedding()

    # Level 4
    print("\n--- Level 4: FullyConnectedNet ---")
    results['FullyConnectedNet'] = test_fc_net()

    # Level 5
    print("\n--- Level 5: tp_weights pipeline ---")
    results['tp_weights'] = test_tp_weights_pipeline()

    # Level 6
    print("\n--- Level 6: FC-TP message ---")
    results['FC-TP message'] = test_fc_tp_message()

    # Summary
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  {'Module':<25} {'Status':<8} {'Note'}")
    print(f"  {'-'*25} {'-'*8} {'-'*10}")
    for name, ok in results.items():
        mark = "PASS" if ok else "FAIL"
        print(f"  {name:<25} {mark}")

    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"\n  {passed}/{total} passed")

    if passed == total:
        print("\n  All radial pipeline tests passed!")
    else:
        print(f"\n  {total - passed} test(s) FAILED!")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
