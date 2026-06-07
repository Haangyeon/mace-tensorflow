"""
InteractionBlock Alignment Tests
==================================

9-level alignment tests for Milestone 3:

Level 1: skip_tp (FC-TP: node_feats x node_attrs -> hidden_irreps)
Level 2: linear_up (e3nn Linear: node_feats_irreps -> edge_irreps)
Level 3: conv_tp_weights (FC-Net: edge_feats -> tp_weights)
Level 4: conv_tp (uvu TP: sender_feats x edge_attrs x tp_weights -> mji)
Level 5: scatter_sum (mji -> message)
Level 6: post_linear + avg_N (message -> message_normed)
Level 7: reshape_irreps (message_normed -> 3D output)
Level 8: InteractionBlock (full forward)
Level 9: ProductBasisBlock (SC + residual)

Usage:
    1. Generate PT reference data (in mace env):
       conda run -n mace python tf_mace/gen_interaction_data.py
    2. Run TF alignment:
       python tf_mace/test_interaction.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TOLERANCE = 1e-10
E3NN_FLOAT32_LIMIT = 2e-7
REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')


def decode_str(s):
    if isinstance(s, bytes):
        return s.decode('utf-8')
    return str(s)


def load_e3nn_linear_weights(tf_linear, data, prefix):
    """Load e3nn.o3.Linear weights into TF EquivariantLinear.

    New EquivariantLinear uses instruction-based flat weight, matching e3nn.
    Simply load the flat weight and bias directly.

    Saved data keys:
    - {prefix}_weight_flat: flat weight array
    - {prefix}_weight_numel: int
    - {prefix}_bias_flat: flat bias (may be empty)
    - {prefix}_bias_numel: int
    - {prefix}_irreps_in: str
    - {prefix}_irreps_out: str
    - {prefix}_n_instructions: int
    """
    # Load flat weight directly
    weight_flat = data[f'{prefix}_weight_flat']
    tf_linear.weight.assign(weight_flat.astype(np.float64))

    # Load bias if present
    if f'{prefix}_bias_flat' in data:
        bias_flat = data[f'{prefix}_bias_flat']
        if bias_flat.size > 0 and tf_linear.use_bias:
            tf_linear.bias.assign(bias_flat.astype(np.float64))


def test_skip_tp():
    """Level 1: skip_tp (FC-TP: node_feats x node_attrs -> hidden_irreps)"""
    import tensorflow as tf
    from tf_mace.layers import FullyConnectedTensorProduct
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    node_feats = data['node_feats']
    node_attrs = data['node_attrs']
    sc_pt = data['sc']

    irreps_in1 = Irreps(decode_str(data['skip_tp_irreps_in1']))
    irreps_in2 = Irreps(decode_str(data['skip_tp_irreps_in2']))
    irreps_out = Irreps(decode_str(data['skip_tp_irreps_out']))

    skip_tp = FullyConnectedTensorProduct(irreps_in1, irreps_in2, irreps_out, dtype=tf.float64)

    # Load weights from PT reference
    if 'skip_tp_internal_weight' in data:
        flat_weight = data['skip_tp_internal_weight']
        offset = 0
        for idx, instr in enumerate(skip_tp.instructions):
            mul_out = instr['mul_out']
            mul1 = instr['mul1']
            mul2 = instr['mul2']
            size = mul_out * mul1 * mul2
            # e3nn flat weight order: (mul1, mul2, mul_out) row-major
            w_flat = flat_weight[offset:offset + size]
            w = w_flat.reshape(mul1, mul2, mul_out)
            w = w.transpose(2, 0, 1)  # -> (mul_out, mul1, mul2)
            skip_tp.tp_weights[idx].assign(w)
            offset += size

    sc_tf = skip_tp((tf.constant(node_feats, dtype=tf.float64),
                      tf.constant(node_attrs, dtype=tf.float64))).numpy()

    err = float(np.max(np.abs(sc_pt - sc_tf)))
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else " (e3nn float32 CG limit)"
    print(f"  [{status}] skip_tp: max_err={err:.2e}{note}")

    data.close()
    return err < tol


def test_linear_up():
    """Level 2: linear_up (e3nn Linear: node_feats_irreps -> edge_irreps)"""
    import tensorflow as tf
    from tf_mace.layers import EquivariantLinear
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    node_feats = data['node_feats']
    node_feats_up_pt = data['node_feats_up']

    irreps_in = Irreps(decode_str(data['linear_up_irreps_in']))
    irreps_out = Irreps(decode_str(data['linear_up_irreps_out']))

    linear_up = EquivariantLinear(irreps_in, irreps_out, dtype=tf.float64)
    load_e3nn_linear_weights(linear_up, data, 'linear_up')

    node_feats_up_tf = linear_up(tf.constant(node_feats, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(node_feats_up_pt - node_feats_up_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] linear_up: max_err={err:.2e}")

    data.close()
    return err < TOLERANCE


def test_conv_tp_weights():
    """Level 3: conv_tp_weights (FC-Net: edge_feats -> tp_weights)"""
    import tensorflow as tf
    from tf_mace.radial import E3nnFullyConnectedNet

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    edge_feats = data['edge_feats']
    tp_weights_pt = data['tp_weights']

    hs = data['conv_tp_weights_hs'].tolist()
    fc_net = E3nnFullyConnectedNet(hs, activation="silu", dtype=tf.float64)

    weights_list = []
    for i in range(len(hs) - 1):
        w = data[f'conv_tp_weights_layer{i}_weight']
        h_in = int(data[f'conv_tp_weights_layer{i}_h_in'])
        h_out = int(data[f'conv_tp_weights_layer{i}_h_out'])
        var_in = float(data[f'conv_tp_weights_layer{i}_var_in'])
        var_out = float(data[f'conv_tp_weights_layer{i}_var_out'])
        has_act = bool(data[f'conv_tp_weights_layer{i}_has_act'])
        weights_list.append((w, h_in, h_out, var_in, var_out, has_act))

    fc_net.set_weights_from_numpy(weights_list)

    tp_weights_tf = fc_net(tf.constant(edge_feats, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(tp_weights_pt - tp_weights_tf)))
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else " (e3nn float32 CG limit)"
    print(f"  [{status}] conv_tp_weights: max_err={err:.2e}{note}")

    data.close()
    return err < tol


def test_conv_tp():
    """Level 4: conv_tp (uvu TP: sender_feats x edge_attrs x tp_weights -> mji)"""
    import tensorflow as tf
    from tf_mace.layers import TensorProductUVU
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    node_feats_up = data['node_feats_up']
    edge_attrs = data['edge_attrs']
    tp_weights = data['tp_weights']
    edge_index = data['edge_index']
    mji_pt = data['mji']

    irreps_in1 = Irreps(decode_str(data['edge_irreps_str']))
    irreps_in2 = Irreps(decode_str(data['edge_attrs_irreps_str']))
    irreps_out = Irreps(decode_str(data['irreps_mid_str']))

    # Build instructions from saved data
    n_instr = int(data['conv_tp_n_instructions'])
    instructions = []
    for idx in range(n_instr):
        i1 = int(data[f'conv_tp_instr_{idx}_i_in1'])
        i2 = int(data[f'conv_tp_instr_{idx}_i_in2'])
        io = int(data[f'conv_tp_instr_{idx}_i_out'])
        mul1_val, _ = irreps_in1[i1]
        mul2_val, _ = irreps_in2[i2]
        mul_out_val, _ = irreps_out[io]
        instr = {
            'i_in1': i1,
            'i_in2': i2,
            'i_out': io,
            'path_shape': data[f'conv_tp_instr_{idx}_path_shape'].tolist(),
            'has_weight': True,
            'l1': int(data[f'conv_tp_instr_{idx}_l1']),
            'l2': int(data[f'conv_tp_instr_{idx}_l2']),
            'L': int(data[f'conv_tp_instr_{idx}_L']),
            'mul1': mul1_val,
            'mul2': mul2_val,
            'mul_out': mul_out_val,
        }
        instructions.append(instr)

    conv_tp = TensorProductUVU(irreps_in1, irreps_in2, irreps_out,
                                instructions=instructions, dtype=tf.float64)

    sender_feats = node_feats_up[edge_index[0]]
    mji_tf = conv_tp((tf.constant(sender_feats, dtype=tf.float64),
                       tf.constant(edge_attrs, dtype=tf.float64)),
                      tp_weights=tf.constant(tp_weights, dtype=tf.float64)).numpy()

    err = float(np.max(np.abs(mji_pt - mji_tf)))
    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else " (e3nn float32 CG limit)"
    print(f"  [{status}] conv_tp: max_err={err:.2e}{note}")

    data.close()
    return err < tol


def test_scatter_sum():
    """Level 5: scatter_sum (mji -> message)"""
    import tensorflow as tf
    from tf_mace.utils import scatter_sum

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    mji = data['mji']
    edge_index = data['edge_index']
    message_pt = data['message']
    n_nodes = int(data['n_nodes'])

    message_tf = scatter_sum(
        tf.constant(mji, dtype=tf.float64),
        tf.constant(edge_index[1], dtype=tf.int32),
        dim=0, dim_size=n_nodes
    ).numpy()

    err = float(np.max(np.abs(message_pt - message_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] scatter_sum: max_err={err:.2e}")

    data.close()
    return err < TOLERANCE


def test_post_linear():
    """Level 6: post_linear + avg_N (message -> message_normed)"""
    import tensorflow as tf
    from tf_mace.layers import EquivariantLinear
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    message = data['message']
    message_linear_pt = data['message_linear']
    message_normed_pt = data['message_normed']
    avg_num_neighbors = float(data['avg_num_neighbors'])

    irreps_in = Irreps(decode_str(data['post_linear_irreps_in']))
    irreps_out = Irreps(decode_str(data['post_linear_irreps_out']))

    linear = EquivariantLinear(irreps_in, irreps_out, dtype=tf.float64)
    load_e3nn_linear_weights(linear, data, 'post_linear')

    message_linear_tf = linear(tf.constant(message, dtype=tf.float64)).numpy()
    err_linear = float(np.max(np.abs(message_linear_pt - message_linear_tf)))

    message_normed_tf = message_linear_tf / avg_num_neighbors
    err_normed = float(np.max(np.abs(message_normed_pt - message_normed_tf)))

    err = max(err_linear, err_normed)
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] post_linear + avg_N: max_err={err:.2e}")
    print(f"         linear err={err_linear:.2e}, normed err={err_normed:.2e}")

    data.close()
    return err < TOLERANCE


def test_reshape_irreps():
    """Level 7: reshape_irreps (message_normed -> 3D output)"""
    import tensorflow as tf
    from tf_mace.irreps_tools import reshape_irreps
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    message_normed = data['message_normed']
    message_3d_pt = data['message_3d']

    irreps = Irreps(decode_str(data['target_irreps_str']))

    message_3d_tf = reshape_irreps(tf.constant(message_normed, dtype=tf.float64), irreps).numpy()

    err = float(np.max(np.abs(message_3d_pt - message_3d_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] reshape_irreps: max_err={err:.2e}")

    data.close()
    return err < TOLERANCE


def test_interaction_block():
    """Level 8: InteractionBlock (full forward)"""
    import tensorflow as tf
    from tf_mace.blocks import RealAgnosticResidualInteractionBlock
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    node_attrs = data['node_attrs']
    node_feats = data['node_feats']
    edge_attrs = data['edge_attrs']
    edge_feats = data['edge_feats']
    edge_index = data['edge_index']
    interaction_out_pt = data['interaction_out']
    sc_out_pt = data['sc_out']

    node_attrs_irreps = Irreps(decode_str(data['node_attrs_irreps_str']))
    node_feats_irreps = Irreps(decode_str(data['node_feats_irreps_str']))
    edge_attrs_irreps = Irreps(decode_str(data['edge_attrs_irreps_str']))
    edge_feats_irreps = Irreps(decode_str(data['edge_feats_irreps_str']))
    target_irreps = Irreps(decode_str(data['target_irreps_str']))
    hidden_irreps = Irreps(decode_str(data['hidden_irreps_str']))
    edge_irreps = Irreps(decode_str(data['edge_irreps_str']))
    avg_num_neighbors = float(data['avg_num_neighbors'])
    radial_MLP = data['radial_MLP'].tolist()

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
        dtype=tf.float64,
    )

    # Load all weights
    # 1. skip_tp weights
    if 'skip_tp_internal_weight' in data:
        flat_weight = data['skip_tp_internal_weight']
        offset = 0
        for idx, instr in enumerate(interaction.skip_tp.instructions):
            mul_out = instr['mul_out']
            mul1 = instr['mul1']
            mul2 = instr['mul2']
            size = mul_out * mul1 * mul2
            w_flat = flat_weight[offset:offset + size]
            w = w_flat.reshape(mul1, mul2, mul_out)
            w = w.transpose(2, 0, 1)
            interaction.skip_tp.tp_weights[idx].assign(w)
            offset += size

    # 2. linear_up weights
    load_e3nn_linear_weights(interaction.linear_up, data, 'linear_up')

    # 3. conv_tp_weights (FC-Net)
    hs = data['conv_tp_weights_hs'].tolist()
    weights_list = []
    for i in range(len(hs) - 1):
        w = data[f'conv_tp_weights_layer{i}_weight']
        h_in = int(data[f'conv_tp_weights_layer{i}_h_in'])
        h_out = int(data[f'conv_tp_weights_layer{i}_h_out'])
        var_in = float(data[f'conv_tp_weights_layer{i}_var_in'])
        var_out = float(data[f'conv_tp_weights_layer{i}_var_out'])
        has_act = bool(data[f'conv_tp_weights_layer{i}_has_act'])
        weights_list.append((w, h_in, h_out, var_in, var_out, has_act))
    interaction.conv_tp_weights.set_weights_from_numpy(weights_list)

    # 4. post_linear weights
    load_e3nn_linear_weights(interaction.linear, data, 'post_linear')

    # Forward pass
    interaction_out_tf, sc_out_tf = interaction(
        node_attrs=tf.constant(node_attrs, dtype=tf.float64),
        node_feats=tf.constant(node_feats, dtype=tf.float64),
        edge_attrs=tf.constant(edge_attrs, dtype=tf.float64),
        edge_feats=tf.constant(edge_feats, dtype=tf.float64),
        edge_index=tf.constant(edge_index, dtype=tf.int32),
    )

    err_out = float(np.max(np.abs(interaction_out_pt - interaction_out_tf.numpy())))
    err_sc = float(np.max(np.abs(sc_out_pt - sc_out_tf.numpy())))
    err = max(err_out, err_sc)

    tol = E3NN_FLOAT32_LIMIT
    status = "PASS" if err < tol else "FAIL"
    note = "" if err < TOLERANCE else " (e3nn float32 CG limit)"
    print(f"  [{status}] InteractionBlock: max_err={err:.2e}{note}")
    print(f"         output err={err_out:.2e}, sc err={err_sc:.2e}")

    data.close()
    return err < tol


def test_product_basis_block():
    """Level 9: ProductBasisBlock (SC + residual)"""
    import tensorflow as tf
    from tf_mace.blocks import EquivariantProductBasisBlock
    from tf_mace.irreps import Irreps

    path = os.path.join(REF_DIR, 'interaction.npz')
    data = np.load(path, allow_pickle=True)

    interaction_out = data['interaction_out']
    sc_out = data['sc_out']
    node_attrs = data['node_attrs']
    product_out_pt = data['product_out']

    target_irreps = Irreps(decode_str(data['target_irreps_str']))
    hidden_irreps = Irreps(decode_str(data['hidden_irreps_str']))
    correlation = int(data['correlation'])
    num_elements = int(data['num_elements'])

    product = EquivariantProductBasisBlock(
        node_feats_irreps=target_irreps,
        target_irreps=hidden_irreps,
        correlation=correlation,
        num_elements=num_elements,
        dtype=tf.float64,
    )

    # Load SC weights
    sc_prefix = 'sc'
    for i, contraction in enumerate(product.symmetric_contractions.contractions):
        # U matrices (must be set before weights)
        for nu in range(1, contraction.correlation + 1):
            U_data = data[f'{sc_prefix}_contraction{i}_U_{nu}']
            contraction.set_U_matrix(nu, U_data)

        # weights_max and weights_list
        weights_max_data = data[f'{sc_prefix}_contraction{i}_weights_max']
        weights_list_data = []
        j = 0
        while f'{sc_prefix}_contraction{i}_weights_{j}' in data:
            weights_list_data.append(data[f'{sc_prefix}_contraction{i}_weights_{j}'])
            j += 1
        contraction.set_weights_from_numpy(weights_max_data, weights_list_data)

    # Load product linear weights
    load_e3nn_linear_weights(product.linear, data, 'product_linear')

    product_out_tf = product(
        node_feats=tf.constant(interaction_out, dtype=tf.float64),
        sc=tf.constant(sc_out, dtype=tf.float64),
        node_attrs=tf.constant(node_attrs, dtype=tf.float64),
    ).numpy()

    err = float(np.max(np.abs(product_out_pt - product_out_tf)))
    status = "PASS" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] ProductBasisBlock: max_err={err:.2e}")

    data.close()
    return err < TOLERANCE


def main():
    print("=" * 60)
    print(" InteractionBlock Alignment Tests")
    print("=" * 60)
    print(f" Tolerance: {TOLERANCE:.0e} (e3nn float32 limit: {E3NN_FLOAT32_LIMIT:.0e})")

    try:
        import tensorflow as tf
        print(f" TensorFlow: {tf.__version__}")
    except ImportError:
        print(" ERROR: TensorFlow not available!")
        return False

    results = {}

    print("\n--- Level 1: skip_tp ---")
    results['skip_tp'] = test_skip_tp()

    print("\n--- Level 2: linear_up ---")
    results['linear_up'] = test_linear_up()

    print("\n--- Level 3: conv_tp_weights ---")
    results['conv_tp_weights'] = test_conv_tp_weights()

    print("\n--- Level 4: conv_tp ---")
    results['conv_tp'] = test_conv_tp()

    print("\n--- Level 5: scatter_sum ---")
    results['scatter_sum'] = test_scatter_sum()

    print("\n--- Level 6: post_linear + avg_N ---")
    results['post_linear'] = test_post_linear()

    print("\n--- Level 7: reshape_irreps ---")
    results['reshape_irreps'] = test_reshape_irreps()

    print("\n--- Level 8: InteractionBlock ---")
    results['InteractionBlock'] = test_interaction_block()

    print("\n--- Level 9: ProductBasisBlock ---")
    results['ProductBasisBlock'] = test_product_basis_block()

    # Summary
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  {'Level':<3} {'Module':<25} {'Status':<8}")
    print(f"  {'-'*3} {'-'*25} {'-'*8}")
    for i, (name, ok) in enumerate(results.items(), 1):
        mark = "PASS" if ok else "FAIL"
        print(f"  {i:<3} {name:<25} {mark}")

    passed = sum(1 for v in results.values() if v)
    total = len(results)
    print(f"\n  {passed}/{total} passed")

    if passed == total:
        print("\n  All interaction block tests passed!")
    else:
        print(f"\n  {total - passed} test(s) FAILED!")

    return passed == total


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
