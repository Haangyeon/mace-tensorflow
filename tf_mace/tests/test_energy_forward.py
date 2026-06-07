"""
Milestone 4: Energy Forward Alignment Tests
============================================

Tests complete positions → total_energy forward pass
against PyTorch MACE reference data.

Each test case verifies:
1. edge_vectors / edge_lengths
2. edge_sh / edge_feats
3. node_feats_init
4. Per-layer interaction_out / product_out
5. E0 / readout_node_es / atomic_energies
6. total_energy

Usage:
    python tf_mace/test_energy_forward.py
"""

import os
import sys
import numpy as np
import tensorflow as tf

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.irreps import Irreps
from tf_mace.model import MACEEnergyModel, LinearReadoutBlock, NonLinearReadoutBlock

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

# Tolerances per category
TOL_GEOMETRY = 1e-12      # edge_vectors, edge_lengths
TOL_HARMONICS = 1e-10     # edge_sh, node_feats_init, E0
TOL_RADIAL = 1e-7         # edge_feats — inherent ~7e-8 error from TF vs numpy sin(wx)/x)
TOL_INTERACTION = 1e-7    # interaction_out, product_out, node_feats
TOL_ENERGY = 1e-7         # atomic_energies, total_energy
TOL_READOUT_LAYER = 2e-7  # per-layer readout — accumulated from edge_feats through multiple layers


def load_ref_data(case_name):
    """Load reference data for a test case."""
    filepath = os.path.join(REF_DIR, f'energy_{case_name}.npz')
    if not os.path.exists(filepath):
        return None
    return np.load(filepath, allow_pickle=True)


def decode_str(arr):
    """Decode numpy string array to Python string."""
    if isinstance(arr, np.ndarray):
        return str(arr)
    return str(arr)


def build_model(data):
    """Build MACEEnergyModel from reference data configuration."""
    num_interactions = int(data['num_interactions'])
    correlation = data['correlation'].tolist()
    hidden_irreps_str = decode_str(data['hidden_irreps_str'])
    num_elements = int(data['num_elements'])
    r_max = float(data['r_max'])
    num_bessel = int(data['num_bessel'])
    num_polynomial_cutoff = int(data['num_polynomial_cutoff'])
    max_ell = int(data['max_ell'])
    avg_num_neighbors = float(data['avg_num_neighbors'])
    # Use model_atomic_energies (from PT model buffer) instead of atomic_energies (constructor input)
    # They may differ slightly due to float precision in PT
    if 'model_atomic_energies' in data:
        atomic_energies = data['model_atomic_energies']
    else:
        atomic_energies = data['atomic_energies']

    model = MACEEnergyModel(
        r_max=r_max,
        num_bessel=num_bessel,
        num_polynomial_cutoff=num_polynomial_cutoff,
        max_ell=max_ell,
        num_interactions=num_interactions,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps_str,
        correlation=correlation,
        atomic_energies=atomic_energies,
        avg_num_neighbors=avg_num_neighbors,
        radial_MLP=[64, 64, 64],
        apply_cutoff=True,
        use_last_readout_only=False,
        dtype=tf.float64,
    )
    return model


def load_weights_into_model(model, data):
    """Load PyTorch weights into TF model."""
    from tf_mace.layers import EquivariantLinear

    # Node embedding
    if 'node_embedding_weight_flat' in data:
        model.node_embedding.linear.weight.assign(
            data['node_embedding_weight_flat'].astype(np.float64)
        )

    # Bessel weights (deterministic: pi/r_max * linspace, no need to load)
    # Skip: BesselBasis.bessel_weights is tf.constant, not tf.Variable

    # Per-interaction weights
    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'

        # skip_tp (FullyConnectedTensorProduct — flat weight)
        if f'{prefix}_skip_tp_weight_flat' in data:
            interaction.skip_tp.set_weights_from_flat(
                data[f'{prefix}_skip_tp_weight_flat'].astype(np.float64)
            )

        # linear_up
        if f'{prefix}_linear_up_weight_flat' in data:
            interaction.linear_up.weight.assign(
                data[f'{prefix}_linear_up_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_bias_flat' in data:
            bias = data[f'{prefix}_linear_up_bias_flat']
            if bias.size > 0 and interaction.linear_up.use_bias:
                interaction.linear_up.bias.assign(bias.astype(np.float64))

        # conv_tp_weights (FC-Net)
        if f'{prefix}_conv_tp_weights_hs' in data:
            hs = data[f'{prefix}_conv_tp_weights_hs'].tolist()
            for j in range(len(hs) - 1):
                w = data[f'{prefix}_conv_tp_weights_layer{j}_weight']
                interaction.conv_tp_weights.layer_weights[j].assign(w.astype(np.float64))
                # Load normalization params
                h_in_key = f'{prefix}_conv_tp_weights_layer{j}_h_in'
                var_in_key = f'{prefix}_conv_tp_weights_layer{j}_var_in'
                var_out_key = f'{prefix}_conv_tp_weights_layer{j}_var_out'
                has_act_key = f'{prefix}_conv_tp_weights_layer{j}_has_act'
                if h_in_key in data:
                    interaction.conv_tp_weights.layer_h_in[j] = int(data[h_in_key])
                if var_in_key in data:
                    interaction.conv_tp_weights.layer_var_in[j] = float(data[var_in_key])
                if var_out_key in data:
                    interaction.conv_tp_weights.layer_var_out[j] = float(data[var_out_key])
                if has_act_key in data:
                    interaction.conv_tp_weights.layer_has_act[j] = bool(data[has_act_key])

        # linear (post-linear)
        if f'{prefix}_linear_weight_flat' in data:
            interaction.linear.weight.assign(
                data[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in data:
            bias = data[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and interaction.linear.use_bias:
                interaction.linear.bias.assign(bias.astype(np.float64))

    # Per-product weights
    for i, product in enumerate(model.products):
        prefix = f'product{i}'

        # SymmetricContraction
        sc_prefix = f'{prefix}_sc'
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            # U matrices
            for nu in range(1, contraction.correlation + 1):
                key = f'{sc_prefix}_contraction{j}_U_{nu}'
                if key in data:
                    contraction.set_U_matrix(nu, data[key])

            # weights
            key_max = f'{sc_prefix}_contraction{j}_weights_max'
            if key_max in data:
                weights_max = data[key_max]
                weights_list = []
                k = 0
                while f'{sc_prefix}_contraction{j}_weights_{k}' in data:
                    weights_list.append(data[f'{sc_prefix}_contraction{j}_weights_{k}'])
                    k += 1
                contraction.set_weights_from_numpy(weights_max, weights_list)

        # linear
        if f'{prefix}_linear_weight_flat' in data:
            product.linear.weight.assign(
                data[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in data:
            bias = data[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and product.linear.use_bias:
                product.linear.bias.assign(bias.astype(np.float64))

    # Readout weights
    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        is_nonlinear = bool(data.get(f'{prefix}_is_nonlinear', False))

        if is_nonlinear:
            # NonLinearReadoutBlock: linear_1 + linear_2
            if f'{prefix}_linear_1_weight_flat' in data:
                readout.linear_1.weight.assign(
                    data[f'{prefix}_linear_1_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_linear_1_bias_flat' in data:
                bias = data[f'{prefix}_linear_1_bias_flat']
                if bias.size > 0 and readout.linear_1.use_bias:
                    readout.linear_1.bias.assign(bias.astype(np.float64))
            if f'{prefix}_linear_2_weight_flat' in data:
                readout.linear_2.weight.assign(
                    data[f'{prefix}_linear_2_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_linear_2_bias_flat' in data:
                bias = data[f'{prefix}_linear_2_bias_flat']
                if bias.size > 0 and readout.linear_2.use_bias:
                    readout.linear_2.bias.assign(bias.astype(np.float64))
        else:
            # LinearReadoutBlock: single linear
            if f'{prefix}_weight_flat' in data:
                readout.linear.weight.assign(
                    data[f'{prefix}_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_bias_flat' in data:
                bias = data[f'{prefix}_bias_flat']
                if bias.size > 0 and readout.linear.use_bias:
                    readout.linear.bias.assign(bias.astype(np.float64))


def run_case(case_name):
    """Run alignment test for one case."""
    print(f"\n{'='*60}")
    print(f"Test Case: {case_name}")
    print(f"{'='*60}")

    data = load_ref_data(case_name)
    if data is None:
        print(f"  [SKIP] Reference data not found")
        return None

    # Build model
    model = build_model(data)
    load_weights_into_model(model, data)

    # Prepare inputs
    positions = tf.constant(data['positions'], dtype=tf.float64)
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)

    inputs = {
        'positions': positions,
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
    }

    # Run forward
    output = model(inputs)

    # Compare intermediate results
    results = {}
    all_pass = True

    def compare(name, tf_val, pt_val, tol=TOL_INTERACTION):
        nonlocal all_pass
        tf_np = tf_val.numpy() if isinstance(tf_val, tf.Tensor) else tf_val
        pt_np = pt_val if isinstance(pt_val, np.ndarray) else np.array(pt_val)

        # Handle shape mismatches (e.g., squeeze)
        if tf_np.shape != pt_np.shape:
            if tf_np.squeeze().shape == pt_np.squeeze().shape:
                tf_np = tf_np.squeeze()
                pt_np = pt_np.squeeze()
            else:
                print(f"  [FAIL] {name}: shape mismatch TF={tf_np.shape} vs PT={pt_np.shape}")
                all_pass = False
                results[name] = float('inf')
                return

        err = float(np.max(np.abs(tf_np - pt_np)))
        status = "PASS" if err < tol else "FAIL"
        if err >= tol:
            all_pass = False
        print(f"  [{status}] {name}: max_err={err:.2e} (tol={tol:.0e})")
        results[name] = err

    # 1. Edge vectors and lengths (geometry, tight tolerance)
    compare('edge_vectors', output['vectors'], data['vectors'], TOL_GEOMETRY)
    compare('edge_lengths', output['lengths'], data['lengths'], TOL_GEOMETRY)

    # 2. Edge attributes (harmonics)
    compare('edge_attrs', output['edge_attrs'], data['edge_attrs'], TOL_HARMONICS)

    # 3. Edge features (radial embedding — TF vs numpy sin precision)
    compare('edge_feats', output['edge_feats'], data['edge_feats'], TOL_RADIAL)

    # 4. Node features init
    compare('node_feats_init', output['node_feats_init'], data['node_feats_init'], TOL_HARMONICS)

    # 5. E0
    compare('node_e0', output['node_e0'], data['node_e0'], TOL_HARMONICS)
    compare('e0', output['e0'], data['e0'], TOL_HARMONICS)

    # 6. Per-layer results
    num_interactions = int(data['num_interactions'])
    for i in range(num_interactions):
        # Interaction output (3D tensor)
        key = f'layer{i}_interaction_out'
        if key in data:
            compare(f'layer{i}_interaction_out', output['layer_outputs'][i]['interaction_out'],
                    data[key], TOL_INTERACTION)

        # Skip connection
        key = f'layer{i}_sc'
        if key in data:
            compare(f'layer{i}_sc', output['layer_outputs'][i]['sc'],
                    data[key], TOL_INTERACTION)

        # Product output
        key = f'layer{i}_product_out'
        if key in data:
            compare(f'layer{i}_product_out', output['layer_outputs'][i]['product_out'],
                    data[key], TOL_INTERACTION)

    # 7. Readout
    compare('readout_node_es', output['readout_node_es'], data['readout_node_es'], TOL_ENERGY)
    compare('readout_energy', output['readout_energy'], data['readout_energy'], TOL_ENERGY)

    # Per-layer readout (relaxed tolerance — accumulated edge_feats error)
    for i in range(num_interactions):
        key_es = f'readout{i}_node_es'
        key_e = f'readout{i}_energy'
        if key_es in data and i < len(output['readout_node_es_list']):
            compare(f'readout{i}_node_es', output['readout_node_es_list'][i],
                    data[key_es], TOL_READOUT_LAYER)
        if key_e in data and i < len(output['readout_energy_list']):
            compare(f'readout{i}_energy', output['readout_energy_list'][i],
                    data[key_e], TOL_READOUT_LAYER)

    # 8. Total energy
    compare('total_energy', output['energy'], data['total_energy'], TOL_ENERGY)

    # 9. Atomic energies (per-atom total = node_e0 + readout_node_es)
    compare('atomic_energies', output['atomic_energies'], data['node_energy'], TOL_ENERGY)

    data.close()
    return all_pass, results


def main():
    print("=" * 60)
    print(" Milestone 4: Energy Forward Alignment Tests")
    print("=" * 60)
    print(f" Tolerances: geometry={TOL_GEOMETRY:.0e}, harmonics={TOL_HARMONICS:.0e}")
    print(f"             radial={TOL_RADIAL:.0e}, interaction={TOL_INTERACTION:.0e}")
    print(f"             energy={TOL_ENERGY:.0e}, readout_layer={TOL_READOUT_LAYER:.0e}")
    print(f" TensorFlow: {tf.__version__}")

    cases = [
        'case1_H2O',
        'case2_CH4',
        'case3_random8',
        'case4_random8_large',
    ]

    all_results = {}
    for case in cases:
        result = run_case(case)
        if result is not None:
            all_results[case] = result

    # Summary table
    print(f"\n{'='*60}")
    print(" Summary Table")
    print(f"{'='*60}")
    print(f"| Case | Status | Max Error |")
    print(f"|---|---|---|")
    for case, (passed, results) in all_results.items():
        status = "PASS" if passed else "FAIL"
        max_err = max(results.values()) if results else 0
        print(f"| {case} | {status} | {max_err:.2e} |")

    total = len(all_results)
    passed = sum(1 for _, (p, _) in all_results.items() if p)
    print(f"\n  {passed}/{total} passed")


if __name__ == '__main__':
    main()
