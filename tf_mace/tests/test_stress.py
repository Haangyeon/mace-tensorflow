"""
Milestone 6: Stress/Virial Alignment Tests
============================================

Tests stress and virials using MACE's strain-based approach:
  virial = -dE/d(displacement) where displacement is a symmetric strain tensor
  stress = -virials / volume (MACE convention: stress = dE/d(displacement)/volume)

A. PyTorch MACE stress/virial alignment
B. Finite-difference strain check (perturb displacement tensor)

Usage:
    python tf_mace/test_stress.py
"""

import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.irreps import Irreps
from tf_mace.model import MACEEnergyModel

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

TOL_STRESS = 1e-4
TOL_VIRIAL = 1e-4
TOL_FD_STRAIN = 1e-4


def load_ref_data(case_name):
    filepath = os.path.join(REF_DIR, f'stress_{case_name}.npz')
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
    """Load weights from stress reference data."""
    # Node embedding
    if 'node_embedding_weight_flat' in data:
        model.node_embedding.linear.weight.assign(
            data['node_embedding_weight_flat'].astype(np.float64)
        )

    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'
        if f'{prefix}_skip_tp_weight_flat' in data:
            interaction.skip_tp.set_weights_from_flat(
                data[f'{prefix}_skip_tp_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_weight_flat' in data:
            interaction.linear_up.weight.assign(
                data[f'{prefix}_linear_up_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_bias_flat' in data:
            bias = data[f'{prefix}_linear_up_bias_flat']
            if bias.size > 0 and interaction.linear_up.use_bias:
                interaction.linear_up.bias.assign(bias.astype(np.float64))
        if f'{prefix}_conv_tp_weights_hs' in data:
            hs = data[f'{prefix}_conv_tp_weights_hs'].tolist()
            for j in range(len(hs) - 1):
                w = data[f'{prefix}_conv_tp_weights_layer{j}_weight']
                interaction.conv_tp_weights.layer_weights[j].assign(w.astype(np.float64))
                for key, attr in [
                    (f'{prefix}_conv_tp_weights_layer{j}_h_in', 'layer_h_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_in', 'layer_var_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_out', 'layer_var_out'),
                    (f'{prefix}_conv_tp_weights_layer{j}_has_act', 'layer_has_act'),
                ]:
                    if key in data:
                        val = data[key]
                        getattr(interaction.conv_tp_weights, attr)[j] = int(val) if 'h_in' in key or 'has_act' in key else float(val)
        if f'{prefix}_linear_weight_flat' in data:
            interaction.linear.weight.assign(
                data[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in data:
            bias = data[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and interaction.linear.use_bias:
                interaction.linear.bias.assign(bias.astype(np.float64))

    for i, product in enumerate(model.products):
        prefix = f'product{i}'
        sc_prefix = f'{prefix}_sc'
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            for nu in range(1, contraction.correlation + 1):
                key = f'{sc_prefix}_contraction{j}_U_{nu}'
                if key in data:
                    contraction.set_U_matrix(nu, data[key])
            key_max = f'{sc_prefix}_contraction{j}_weights_max'
            if key_max in data:
                weights_max = data[key_max]
                weights_list = []
                k = 0
                while f'{sc_prefix}_contraction{j}_weights_{k}' in data:
                    weights_list.append(data[f'{sc_prefix}_contraction{j}_weights_{k}'])
                    k += 1
                contraction.set_weights_from_numpy(weights_max, weights_list)
        if f'{prefix}_linear_weight_flat' in data:
            product.linear.weight.assign(
                data[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in data:
            bias = data[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and product.linear.use_bias:
                product.linear.bias.assign(bias.astype(np.float64))

    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        is_nonlinear = bool(data.get(f'{prefix}_is_nonlinear', False))
        if is_nonlinear:
            for ln in ['linear_1', 'linear_2']:
                if f'{prefix}_{ln}_weight_flat' in data:
                    getattr(readout, ln).weight.assign(
                        data[f'{prefix}_{ln}_weight_flat'].astype(np.float64)
                    )
                if f'{prefix}_{ln}_bias_flat' in data:
                    bias = data[f'{prefix}_{ln}_bias_flat']
                    if bias.size > 0 and getattr(readout, ln).use_bias:
                        getattr(readout, ln).bias.assign(bias.astype(np.float64))
        else:
            if f'{prefix}_weight_flat' in data:
                readout.linear.weight.assign(
                    data[f'{prefix}_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_bias_flat' in data:
                bias = data[f'{prefix}_bias_flat']
                if bias.size > 0 and readout.linear.use_bias:
                    readout.linear.bias.assign(bias.astype(np.float64))


def test_stress_alignment(case_name):
    """Test stress/virial alignment against PyTorch reference."""
    data = load_ref_data(case_name)
    if data is None:
        return None

    model = build_model(data)
    load_weights_into_model(model, data)

    positions = tf.constant(data['positions'], dtype=tf.float64)
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)
    shifts = tf.constant(data['shifts'], dtype=tf.float64)
    cell = tf.constant(data['cell'], dtype=tf.float64)

    inputs = {
        'positions': positions,
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
        'shifts': shifts,
        'cell': cell,
    }

    output = model(inputs, compute_force=True, compute_stress=True)

    pt_energy = data['total_energy']
    pt_forces = data['forces']
    pt_stress = data['stress']
    pt_virials = data['virials']

    tf_energy = output['energy'].numpy()
    tf_forces = output['forces'].numpy()
    tf_stress = output['stress'].numpy()
    tf_virials = output['virials'].numpy()

    e_err = float(np.max(np.abs(tf_energy - pt_energy)))
    f_err = float(np.max(np.abs(tf_forces - pt_forces)))
    stress_err = float(np.max(np.abs(tf_stress - pt_stress)))
    virial_err = float(np.max(np.abs(tf_virials - pt_virials)))

    data.close()
    return {
        'e_err': e_err,
        'f_err': f_err,
        'stress_err': stress_err,
        'virial_err': virial_err,
        'stress_pass': stress_err < TOL_STRESS,
        'virial_pass': virial_err < TOL_VIRIAL,
    }


def _apply_strain(positions_np, cell_np, unit_shifts_np, edge_index_np, batch_np,
                  sym_disp_np):
    """Apply symmetric strain to positions, cell, and recompute shifts.

    Args:
        positions_np: (n_atoms, 3)
        cell_np: (3, 3)
        unit_shifts_np: (n_edges, 3) integer shifts
        edge_index_np: (2, n_edges)
        batch_np: (n_atoms,) int
        sym_disp_np: (1, 3, 3) symmetric displacement tensor

    Returns:
        positions_strained, shifts_strained (real-space)
    """
    cell_3d = cell_np.reshape(1, 3, 3)

    # Strain positions: r_new = r + r @ eps
    pos_strain = np.einsum('ni,nic->nc', positions_np,
                           sym_disp_np[batch_np])
    positions_strained = positions_np + pos_strain

    # Strain cell: h_new = h + h @ eps
    cell_strained = cell_3d + np.matmul(cell_3d, sym_disp_np)

    # Recompute shifts from strained cell
    sender = edge_index_np[0]
    batch_sender = batch_np[sender]
    shifts_strained = np.einsum('ni,nic->nc', unit_shifts_np,
                                cell_strained[batch_sender])

    return positions_strained, shifts_strained


def test_fd_strain(case_name, eps=1e-5):
    """Finite-difference check: virial_ab = -dE/d(displacement_ab).

    Perturbs the displacement (strain) tensor and verifies:
    virial_ab ≈ -(E(D+eps*e_ab) - E(D-eps*e_ab)) / (2*eps)
    """
    data = load_ref_data(case_name)
    if data is None:
        return None

    model = build_model(data)
    load_weights_into_model(model, data)

    positions_np = data['positions'].copy()
    cell_np = data['cell'].copy()
    unit_shifts_np = data['shifts'].copy()
    edge_index_np = data['edge_index'].copy()
    batch_np = data['batch'].copy().astype(np.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    edge_index = tf.constant(edge_index_np, dtype=tf.int32)
    batch = tf.constant(batch_np, dtype=tf.int32)

    # Compute analytical virial
    inputs = {
        'positions': tf.constant(positions_np, dtype=tf.float64),
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
        'shifts': tf.constant(unit_shifts_np, dtype=tf.float64),
        'cell': tf.constant(cell_np, dtype=tf.float64),
    }
    output = model(inputs, compute_stress=True)
    tf_virials = output['virials'].numpy()  # (1, 3, 3)

    # FD: perturb displacement tensor
    fd_virials = np.zeros((3, 3), dtype=np.float64)

    for a in range(3):
        for b in range(3):
            # Create displacement perturbation
            disp_ab = np.zeros((1, 3, 3), dtype=np.float64)
            disp_ab[0, a, b] = eps
            # Symmetric strain
            sym_disp_plus = 0.5 * (disp_ab + disp_ab.transpose(0, 2, 1))
            sym_disp_minus = -sym_disp_plus

            # Apply strain and compute energies
            pos_plus, shifts_plus = _apply_strain(
                positions_np, cell_np, unit_shifts_np, edge_index_np,
                batch_np, sym_disp_plus)
            pos_minus, shifts_minus = _apply_strain(
                positions_np, cell_np, unit_shifts_np, edge_index_np,
                batch_np, sym_disp_minus)

            inp_plus = {
                'positions': tf.constant(pos_plus, dtype=tf.float64),
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
                'shifts': tf.constant(shifts_plus, dtype=tf.float64),
                'cell': None,  # shifts are already real-space
            }
            inp_minus = {
                'positions': tf.constant(pos_minus, dtype=tf.float64),
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
                'shifts': tf.constant(shifts_minus, dtype=tf.float64),
                'cell': None,
            }

            e_plus = model(inp_plus)['energy'].numpy()[0]
            e_minus = model(inp_minus)['energy'].numpy()[0]

            # virial_ab = -dE/d(displacement_ab)
            fd_virials[a, b] = -(e_plus - e_minus) / (2 * eps)

    fd_err = float(np.max(np.abs(tf_virials[0] - fd_virials)))

    data.close()
    return {
        'fd_strain_err': fd_err,
        'fd_strain_pass': fd_err < TOL_FD_STRAIN,
        'eps': eps,
    }


def main():
    print("=" * 60)
    print(" Milestone 6: Stress/Virial Alignment Tests")
    print("=" * 60)
    print(f" Tolerances: stress={TOL_STRESS:.0e}, virial={TOL_VIRIAL:.0e}, FD_strain={TOL_FD_STRAIN:.0e}")
    print(f" TensorFlow: {tf.__version__}")

    cases = ['case1_periodic4', 'case2_periodic8']

    results = {}
    for case in cases:
        print(f"\n{'='*60}")
        print(f"Test Case: {case}")
        print(f"{'='*60}")

        # A: PT alignment
        r_a = test_stress_alignment(case)
        if r_a is None:
            print(f"  [SKIP] No reference data")
            continue

        status_a = "PASS" if (r_a['stress_pass'] and r_a['virial_pass']) else "FAIL"
        print(f"  [A] PT alignment: {status_a}")
        print(f"      E_err={r_a['e_err']:.2e}, F_err={r_a['f_err']:.2e}")
        print(f"      stress_err={r_a['stress_err']:.2e}, virial_err={r_a['virial_err']:.2e}")

        # B: FD strain
        r_b = test_fd_strain(case, eps=1e-6)
        status_b = "PASS" if r_b['fd_strain_pass'] else "FAIL"
        print(f"  [B] FD strain (eps={r_b['eps']}): {status_b}, FD_err={r_b['fd_strain_err']:.2e}")

        results[case] = {'A': r_a, 'B': r_b}

    # Summary
    print(f"\n{'='*60}")
    print(" Milestone 6 Summary: Stress/Virial")
    print(f"{'='*60}")
    print(f"| System | stress_err | virial_err | FD_strain_err | Status |")
    print(f"|---|---:|---:|---:|---|")
    for case, r in results.items():
        a = r['A']
        b = r['B']
        all_pass = a['stress_pass'] and a['virial_pass'] and b['fd_strain_pass']
        status = "PASS" if all_pass else "FAIL"
        print(f"| {case} | {a['stress_err']:.2e} | {a['virial_err']:.2e} | {b['fd_strain_err']:.2e} | {status} |")

    total = len(results)
    passed = sum(1 for r in results.values()
                 if r['A']['stress_pass'] and r['A']['virial_pass'] and r['B']['fd_strain_pass'])
    print(f"\n  {passed}/{total} passed")


if __name__ == '__main__':
    main()
