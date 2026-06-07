"""
Milestone 5: Force Alignment Tests
====================================

Tests forces = -dE/dR computed via GradientTape against:
A. PyTorch MACE autograd reference
B. Finite difference check
C. Rotation equivariance check

Usage:
    python tf_mace/test_forces.py
"""

import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.irreps import Irreps
from tf_mace.model import MACEEnergyModel, LinearReadoutBlock, NonLinearReadoutBlock

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

# Tolerances
TOL_ENERGY = 2e-7       # energy alignment
TOL_FORCE_MAX = 1e-5    # max force component error
TOL_FORCE_MEAN = 1e-6   # mean force component error
TOL_FD = 1e-4           # finite difference check
TOL_ROT_E = 1e-7        # rotation energy invariance
TOL_ROT_F = 1e-5        # rotation force equivariance


def load_ref_data(case_name):
    filepath = os.path.join(REF_DIR, f'force_{case_name}.npz')
    if not os.path.exists(filepath):
        return None
    return np.load(filepath, allow_pickle=True)


def decode_str(arr):
    if isinstance(arr, np.ndarray):
        return str(arr)
    return str(arr)


def build_model(data):
    num_interactions = int(data['num_interactions'])
    correlation = data['correlation'].tolist()
    hidden_irreps_str = decode_str(data['hidden_irreps_str'])
    num_elements = int(data['num_elements'])
    r_max = float(data['r_max'])
    num_bessel = int(data['num_bessel'])
    num_polynomial_cutoff = int(data['num_polynomial_cutoff'])
    max_ell = int(data['max_ell'])
    avg_num_neighbors = float(data['avg_num_neighbors'])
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
    """Load weights from energy reference data (same model, same weights)."""
    # Try force_*.npz first, then fall back to energy_*.npz
    # Force data may not have all weights; load from energy data
    energy_path = os.path.join(REF_DIR, f'energy_{data["case_name"]}')
    if isinstance(data['case_name'], np.ndarray):
        case_name = str(data['case_name'])
    else:
        case_name = data['case_name']

    energy_file = os.path.join(REF_DIR, f'energy_{case_name}.npz')
    if os.path.exists(energy_file):
        edata = np.load(energy_file, allow_pickle=True)
    else:
        edata = data

    # Node embedding
    if 'node_embedding_weight_flat' in edata:
        model.node_embedding.linear.weight.assign(
            edata['node_embedding_weight_flat'].astype(np.float64)
        )

    # Per-interaction weights
    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'
        if f'{prefix}_skip_tp_weight_flat' in edata:
            interaction.skip_tp.set_weights_from_flat(
                edata[f'{prefix}_skip_tp_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_weight_flat' in edata:
            interaction.linear_up.weight.assign(
                edata[f'{prefix}_linear_up_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_up_bias_flat']
            if bias.size > 0 and interaction.linear_up.use_bias:
                interaction.linear_up.bias.assign(bias.astype(np.float64))
        if f'{prefix}_conv_tp_weights_hs' in edata:
            hs = edata[f'{prefix}_conv_tp_weights_hs'].tolist()
            for j in range(len(hs) - 1):
                w = edata[f'{prefix}_conv_tp_weights_layer{j}_weight']
                interaction.conv_tp_weights.layer_weights[j].assign(w.astype(np.float64))
                h_in_key = f'{prefix}_conv_tp_weights_layer{j}_h_in'
                var_in_key = f'{prefix}_conv_tp_weights_layer{j}_var_in'
                var_out_key = f'{prefix}_conv_tp_weights_layer{j}_var_out'
                has_act_key = f'{prefix}_conv_tp_weights_layer{j}_has_act'
                if h_in_key in edata:
                    interaction.conv_tp_weights.layer_h_in[j] = int(edata[h_in_key])
                if var_in_key in edata:
                    interaction.conv_tp_weights.layer_var_in[j] = float(edata[var_in_key])
                if var_out_key in edata:
                    interaction.conv_tp_weights.layer_var_out[j] = float(edata[var_out_key])
                if has_act_key in edata:
                    interaction.conv_tp_weights.layer_has_act[j] = bool(edata[has_act_key])
        if f'{prefix}_linear_weight_flat' in edata:
            interaction.linear.weight.assign(
                edata[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and interaction.linear.use_bias:
                interaction.linear.bias.assign(bias.astype(np.float64))

    # Per-product weights
    for i, product in enumerate(model.products):
        prefix = f'product{i}'
        sc_prefix = f'{prefix}_sc'
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            for nu in range(1, contraction.correlation + 1):
                key = f'{sc_prefix}_contraction{j}_U_{nu}'
                if key in edata:
                    contraction.set_U_matrix(nu, edata[key])
            key_max = f'{sc_prefix}_contraction{j}_weights_max'
            if key_max in edata:
                weights_max = edata[key_max]
                weights_list = []
                k = 0
                while f'{sc_prefix}_contraction{j}_weights_{k}' in edata:
                    weights_list.append(edata[f'{sc_prefix}_contraction{j}_weights_{k}'])
                    k += 1
                contraction.set_weights_from_numpy(weights_max, weights_list)
        if f'{prefix}_linear_weight_flat' in edata:
            product.linear.weight.assign(
                edata[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and product.linear.use_bias:
                product.linear.bias.assign(bias.astype(np.float64))

    # Readout weights
    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        is_nonlinear = bool(edata.get(f'{prefix}_is_nonlinear', False))
        if is_nonlinear:
            if f'{prefix}_linear_1_weight_flat' in edata:
                readout.linear_1.weight.assign(
                    edata[f'{prefix}_linear_1_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_linear_1_bias_flat' in edata:
                bias = edata[f'{prefix}_linear_1_bias_flat']
                if bias.size > 0 and readout.linear_1.use_bias:
                    readout.linear_1.bias.assign(bias.astype(np.float64))
            if f'{prefix}_linear_2_weight_flat' in edata:
                readout.linear_2.weight.assign(
                    edata[f'{prefix}_linear_2_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_linear_2_bias_flat' in edata:
                bias = edata[f'{prefix}_linear_2_bias_flat']
                if bias.size > 0 and readout.linear_2.use_bias:
                    readout.linear_2.bias.assign(bias.astype(np.float64))
        else:
            if f'{prefix}_weight_flat' in edata:
                readout.linear.weight.assign(
                    edata[f'{prefix}_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_bias_flat' in edata:
                bias = edata[f'{prefix}_bias_flat']
                if bias.size > 0 and readout.linear.use_bias:
                    readout.linear.bias.assign(bias.astype(np.float64))

    if edata is not data:
        edata.close()


def random_rotation_matrix(seed=None):
    """Generate a random rotation matrix (SO(3))."""
    rng = np.random.RandomState(seed)
    # QR decomposition of random Gaussian matrix
    A = rng.randn(3, 3)
    Q, R = np.linalg.qr(A)
    # Ensure proper rotation (det=+1)
    Q = Q @ np.diag(np.sign(np.diag(R)))
    if np.linalg.det(Q) < 0:
        Q[:, 0] *= -1
    return Q


# ==============================================================================
# Test A: PyTorch vs TensorFlow force alignment
# ==============================================================================

def test_pt_alignment(case_name):
    """Test force alignment against PyTorch reference."""
    data = load_ref_data(case_name)
    if data is None:
        return None

    model = build_model(data)
    load_weights_into_model(model, data)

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

    output = model(inputs, compute_force=True)

    pt_energy = data['total_energy']
    pt_forces = data['forces']

    tf_energy = output['energy'].numpy()
    tf_forces = output['forces'].numpy()

    e_err = float(np.max(np.abs(tf_energy - pt_energy)))
    f_err_max = float(np.max(np.abs(tf_forces - pt_forces)))
    f_err_mean = float(np.mean(np.abs(tf_forces - pt_forces)))

    e_pass = e_err < TOL_ENERGY
    f_max_pass = f_err_max < TOL_FORCE_MAX
    f_mean_pass = f_err_mean < TOL_FORCE_MEAN

    data.close()
    return {
        'e_err': e_err,
        'f_err_max': f_err_max,
        'f_err_mean': f_err_mean,
        'e_pass': e_pass,
        'f_max_pass': f_max_pass,
        'f_mean_pass': f_mean_pass,
        'all_pass': e_pass and f_max_pass and f_mean_pass,
    }


# ==============================================================================
# Test B: Finite difference check
# ==============================================================================

def test_finite_difference(case_name, eps=1e-4):
    """Check forces against finite difference: F_i ≈ -[E(R+eps*e_i) - E(R-eps*e_i)]/(2*eps)."""
    data = load_ref_data(case_name)
    if data is None:
        return None

    model = build_model(data)
    load_weights_into_model(model, data)

    positions_np = data['positions'].copy()
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)

    n_atoms = positions_np.shape[0]

    # Compute analytical forces
    inputs = {
        'positions': tf.constant(positions_np, dtype=tf.float64),
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
    }
    output = model(inputs, compute_force=True)
    tf_forces = output['forces'].numpy()

    # Finite difference forces
    fd_forces = np.zeros_like(positions_np)
    for i in range(n_atoms):
        for d in range(3):
            pos_plus = positions_np.copy()
            pos_minus = positions_np.copy()
            pos_plus[i, d] += eps
            pos_minus[i, d] -= eps

            inp_plus = {
                'positions': tf.constant(pos_plus, dtype=tf.float64),
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
            }
            inp_minus = {
                'positions': tf.constant(pos_minus, dtype=tf.float64),
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
            }

            e_plus = model(inp_plus, compute_force=False)['energy'].numpy()
            e_minus = model(inp_minus, compute_force=False)['energy'].numpy()

            fd_forces[i, d] = -(e_plus - e_minus) / (2 * eps)

    fd_err = float(np.max(np.abs(tf_forces - fd_forces)))
    fd_pass = fd_err < TOL_FD

    data.close()
    return {
        'fd_err': fd_err,
        'fd_pass': fd_pass,
        'eps': eps,
    }


# ==============================================================================
# Test C: Rotation equivariance
# ==============================================================================

def test_rotation_equivariance(case_name, seed=123):
    """Test E(QR) ≈ E(R) and F(QR) ≈ QF(R)."""
    data = load_ref_data(case_name)
    if data is None:
        return None

    model = build_model(data)
    load_weights_into_model(model, data)

    positions_np = data['positions'].copy()
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)

    Q = random_rotation_matrix(seed=seed)
    positions_rot = positions_np @ Q.T

    # Original
    inputs_orig = {
        'positions': tf.constant(positions_np, dtype=tf.float64),
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
    }
    out_orig = model(inputs_orig, compute_force=True)

    # Rotated
    inputs_rot = {
        'positions': tf.constant(positions_rot, dtype=tf.float64),
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
    }
    out_rot = model(inputs_rot, compute_force=True)

    e_orig = out_orig['energy'].numpy()
    e_rot = out_rot['energy'].numpy()
    f_orig = out_orig['forces'].numpy()
    f_rot = out_rot['forces'].numpy()

    # E(QR) ≈ E(R)
    rot_e_err = float(np.max(np.abs(e_rot - e_orig)))

    # F(QR) ≈ Q F(R)
    f_orig_rotated = f_orig @ Q.T
    rot_f_err = float(np.max(np.abs(f_rot - f_orig_rotated)))

    rot_e_pass = rot_e_err < TOL_ROT_E
    rot_f_pass = rot_f_err < TOL_ROT_F

    data.close()
    return {
        'rot_e_err': rot_e_err,
        'rot_f_err': rot_f_err,
        'rot_e_pass': rot_e_pass,
        'rot_f_pass': rot_f_pass,
    }


def main():
    print("=" * 60)
    print(" Milestone 5: Force Alignment Tests")
    print("=" * 60)
    print(f" Tolerances: E={TOL_ENERGY:.0e}, F_max={TOL_FORCE_MAX:.0e}, F_mean={TOL_FORCE_MEAN:.0e}")
    print(f"             FD={TOL_FD:.0e}, rot_E={TOL_ROT_E:.0e}, rot_F={TOL_ROT_F:.0e}")
    print(f" TensorFlow: {tf.__version__}")

    cases = ['case1_H2O', 'case2_CH4', 'case3_random8', 'case4_random8_large']

    results = {}
    for case in cases:
        print(f"\n{'='*60}")
        print(f"Test Case: {case}")
        print(f"{'='*60}")

        # A: PT alignment
        r_a = test_pt_alignment(case)
        if r_a is None:
            print(f"  [SKIP] No reference data")
            continue

        status_a = "PASS" if r_a['all_pass'] else "FAIL"
        print(f"  [A] PT alignment: {status_a}")
        print(f"      E_err={r_a['e_err']:.2e}, F_max={r_a['f_err_max']:.2e}, F_mean={r_a['f_err_mean']:.2e}")

        # B: Finite difference
        r_b = test_finite_difference(case, eps=1e-4)
        status_b = "PASS" if r_b['fd_pass'] else "FAIL"
        print(f"  [B] Finite diff (eps={r_b['eps']}): {status_b}, FD_err={r_b['fd_err']:.2e}")

        r_b2 = test_finite_difference(case, eps=1e-5)
        status_b2 = "PASS" if r_b2['fd_pass'] else "FAIL"
        print(f"  [B] Finite diff (eps={r_b2['eps']}): {status_b2}, FD_err={r_b2['fd_err']:.2e}")

        # C: Rotation equivariance
        r_c = test_rotation_equivariance(case)
        status_c = "PASS" if (r_c['rot_e_pass'] and r_c['rot_f_pass']) else "FAIL"
        print(f"  [C] Rotation equiv: {status_c}, rot_E={r_c['rot_e_err']:.2e}, rot_F={r_c['rot_f_err']:.2e}")

        results[case] = {
            'A': r_a,
            'B_eps1e4': r_b,
            'B_eps1e5': r_b2,
            'C': r_c,
        }

    # Summary table
    print(f"\n{'='*60}")
    print(" Milestone 5 Summary: Force Alignment")
    print(f"{'='*60}")
    print(f"| System | E_err | F_err_max | F_err_mean | FD_err(1e-4) | FD_err(1e-5) | rot_E_err | rot_F_err | Status |")
    print(f"|---|---:|---:|---:|---:|---:|---:|---:|---|")
    for case, r in results.items():
        a = r['A']
        b = r['B_eps1e4']
        b2 = r['B_eps1e5']
        c = r['C']
        all_pass = a['all_pass'] and b['fd_pass'] and b2['fd_pass'] and c['rot_e_pass'] and c['rot_f_pass']
        status = "PASS" if all_pass else "FAIL"
        print(f"| {case} | {a['e_err']:.2e} | {a['f_err_max']:.2e} | {a['f_err_mean']:.2e} | {b['fd_err']:.2e} | {b2['fd_err']:.2e} | {c['rot_e_err']:.2e} | {c['rot_f_err']:.2e} | {status} |")

    total = len(results)
    passed = sum(1 for r in results.values()
                 if r['A']['all_pass'] and r['B_eps1e4']['fd_pass'] and r['B_eps1e5']['fd_pass']
                 and r['C']['rot_e_pass'] and r['C']['rot_f_pass'])
    print(f"\n  {passed}/{total} passed")


if __name__ == '__main__':
    main()
