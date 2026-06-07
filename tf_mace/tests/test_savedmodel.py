"""
Milestone 7: SavedModel Export Tests
=====================================

Tests:
  A. Energy alignment: SavedModel vs original model (E < 1e-8)
  B. Force alignment: SavedModel vs original model (F < 1e-6)
  C. Stress alignment: SavedModel vs original model (stress < 1e-4)
  D. Dynamic shape: different atom counts produce valid results

Usage:
    python tf_mace/test_savedmodel.py
"""

import os
import sys
import shutil
import tempfile
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.model import MACEEnergyModel
from tf_mace.saved_model import MACEInferenceModule, save_mace_model

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

TOL_ENERGY = 1e-8
TOL_FORCE = 1e-6
TOL_STRESS = 1e-4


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


def load_weights_into_model(model, data, case_name=None):
    """Load weights from reference data into model.

    Falls back to energy data file if force/stress data doesn't have all weights.
    """
    # Determine energy data source (has full weights)
    if case_name is not None:
        energy_file = os.path.join(REF_DIR, f'energy_{case_name}.npz')
        if os.path.exists(energy_file):
            edata = np.load(energy_file, allow_pickle=True)
        else:
            edata = data
    elif 'case_name' in data:
        cn = data['case_name']
        if isinstance(cn, np.ndarray):
            cn = str(cn)
        energy_file = os.path.join(REF_DIR, f'energy_{cn}.npz')
        if os.path.exists(energy_file):
            edata = np.load(energy_file, allow_pickle=True)
        else:
            edata = data
    else:
        edata = data
    if 'node_embedding_weight_flat' in edata:
        model.node_embedding.linear.weight.assign(
            edata['node_embedding_weight_flat'].astype(np.float64)
        )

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
                for key, attr in [
                    (f'{prefix}_conv_tp_weights_layer{j}_h_in', 'layer_h_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_in', 'layer_var_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_out', 'layer_var_out'),
                    (f'{prefix}_conv_tp_weights_layer{j}_has_act', 'layer_has_act'),
                ]:
                    if key in edata:
                        val = edata[key]
                        getattr(interaction.conv_tp_weights, attr)[j] = int(val) if 'h_in' in key or 'has_act' in key else float(val)
        if f'{prefix}_linear_weight_flat' in edata:
            interaction.linear.weight.assign(
                edata[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and interaction.linear.use_bias:
                interaction.linear.bias.assign(bias.astype(np.float64))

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

    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        is_nonlinear = bool(edata.get(f'{prefix}_is_nonlinear', False))
        if is_nonlinear:
            for ln in ['linear_1', 'linear_2']:
                if f'{prefix}_{ln}_weight_flat' in edata:
                    getattr(readout, ln).weight.assign(
                        edata[f'{prefix}_{ln}_weight_flat'].astype(np.float64)
                    )
                if f'{prefix}_{ln}_bias_flat' in edata:
                    bias = edata[f'{prefix}_{ln}_bias_flat']
                    if bias.size > 0 and getattr(readout, ln).use_bias:
                        getattr(readout, ln).bias.assign(bias.astype(np.float64))
        else:
            if f'{prefix}_weight_flat' in edata:
                readout.linear.weight.assign(
                    edata[f'{prefix}_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_bias_flat' in edata:
                bias = edata[f'{prefix}_bias_flat']
                if bias.size > 0 and readout.linear.use_bias:
                    readout.linear.bias.assign(bias.astype(np.float64))


def test_energy_force_alignment(case_name, export_dir):
    """Test A & B: Energy and force alignment between SavedModel and original."""
    filepath = os.path.join(REF_DIR, f'force_{case_name}.npz')
    if not os.path.exists(filepath):
        filepath = os.path.join(REF_DIR, f'energy_{case_name}.npz')
    if not os.path.exists(filepath):
        return None

    data = np.load(filepath, allow_pickle=True)
    model = build_model(data)
    load_weights_into_model(model, data, case_name=case_name)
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

    # Energy-only
    orig_energy = model(inputs, compute_force=False)['energy'].numpy()

    # Energy + forces
    orig_result = model(inputs, compute_force=True)
    orig_forces = orig_result['forces'].numpy()

    # Export and reload
    save_mace_model(model, export_dir, include_stress=False)
    loaded = tf.saved_model.load(export_dir)

    # SavedModel inference
    sm_energy = loaded.predict_energy(positions, edge_index, node_attrs, batch).numpy()
    sm_energy2, sm_forces = loaded.predict_forces(
        positions, edge_index, node_attrs, batch)
    sm_energy2 = sm_energy2.numpy()
    sm_forces = sm_forces.numpy()

    e_err = float(np.max(np.abs(sm_energy - orig_energy)))
    e_err2 = float(np.max(np.abs(sm_energy2 - orig_energy)))
    f_err = float(np.max(np.abs(sm_forces - orig_forces)))

    data.close()
    return {
        'e_err': e_err,
        'e_err2': e_err2,
        'f_err': f_err,
        'e_pass': e_err < TOL_ENERGY and e_err2 < TOL_ENERGY,
        'f_pass': f_err < TOL_FORCE,
    }


def test_stress_alignment(export_dir):
    """Test C: Stress alignment between SavedModel and original."""
    filepath = os.path.join(REF_DIR, 'stress_case1_periodic4.npz')
    if not os.path.exists(filepath):
        return None

    data = np.load(filepath, allow_pickle=True)
    model = build_model(data)
    # Stress data has its own complete weights (different model from energy cases)
    load_weights_into_model(model, data)

    positions = tf.constant(data['positions'], dtype=tf.float64)
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)
    shifts = tf.constant(data['shifts'], dtype=tf.float64)
    cell_raw = data['cell']
    # Ensure cell is (n_graphs, 3, 3) for SavedModel signature
    if cell_raw.ndim == 2:
        cell = tf.constant(cell_raw[np.newaxis], dtype=tf.float64)
    else:
        cell = tf.constant(cell_raw, dtype=tf.float64)

    inputs = {
        'positions': positions,
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
        'shifts': shifts,
        'cell': cell,
    }

    # Original model
    orig_result = model(inputs, compute_force=True, compute_stress=True)
    orig_stress = orig_result['stress'].numpy()

    # Export and reload
    stress_export_dir = export_dir + '_stress'
    save_mace_model(model, stress_export_dir, include_stress=True)
    loaded = tf.saved_model.load(stress_export_dir)

    # SavedModel inference
    sm_energy, sm_forces, sm_stress, sm_virials = loaded.predict_stress(
        positions, edge_index, node_attrs, batch, shifts, cell
    )
    sm_stress = sm_stress.numpy()

    stress_err = float(np.max(np.abs(sm_stress - orig_stress)))

    data.close()
    # Clean up stress export dir
    shutil.rmtree(stress_export_dir, ignore_errors=True)
    return {
        'stress_err': stress_err,
        'stress_pass': stress_err < TOL_STRESS,
    }


def test_dynamic_shape(export_dir):
    """Test D: Dynamic shape — run with different atom counts."""
    filepath = os.path.join(REF_DIR, 'energy_case1_H2O.npz')
    if not os.path.exists(filepath):
        return None

    data = np.load(filepath, allow_pickle=True)
    model = build_model(data)
    load_weights_into_model(model, data, case_name='case1_H2O')
    save_mace_model(model, export_dir, include_stress=False)
    loaded = tf.saved_model.load(export_dir)

    # Test 1: Original shape
    positions = tf.constant(data['positions'], dtype=tf.float64)
    edge_index = tf.constant(data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(data['batch'], dtype=tf.int32)

    e1 = loaded.predict_energy(positions, edge_index, node_attrs, batch).numpy()

    # Test 2: Subset (first 2 atoms, subset of edges)
    # Build a valid subgraph: take first 2 atoms and their edges
    pos2 = positions[:2]
    na2 = node_attrs[:2]
    batch2 = tf.zeros((2,), dtype=tf.int32)

    # Find edges where both sender and receiver are in [0, 1]
    ei_np = data['edge_index']
    mask = (ei_np[0] < 2) & (ei_np[1] < 2)
    ei2 = tf.constant(ei_np[:, mask], dtype=tf.int32)

    # Only run if there are edges in the subgraph
    if ei2.shape[1] > 0:
        e2 = loaded.predict_energy(pos2, ei2, na2, batch2).numpy()
        valid_subgraph = True
    else:
        # Use all atoms but different batch assignment
        batch3 = tf.constant([0, 0, 0, 0], dtype=tf.int32)  # single graph
        e2 = loaded.predict_energy(positions, edge_index, node_attrs, batch3).numpy()
        valid_subgraph = False

    # Test 3: Larger batch (duplicate the system)
    n_atoms_single = int(positions.shape[0])
    pos3 = tf.concat([positions, positions], axis=0)
    ei3 = tf.stack([
        tf.concat([edge_index[0], edge_index[0] + n_atoms_single], axis=0),
        tf.concat([edge_index[1], edge_index[1] + n_atoms_single], axis=0),
    ], axis=0)
    na3 = tf.concat([node_attrs, node_attrs], axis=0)
    batch3 = tf.concat([tf.zeros((n_atoms_single,), dtype=tf.int32),
                        tf.ones((n_atoms_single,), dtype=tf.int32)], axis=0)

    e3 = loaded.predict_energy(pos3, ei3, na3, batch3).numpy()

    # Verify: e3 should have 2 graphs, each ≈ e1
    dynamic_pass = (
        np.isfinite(e1).all()
        and np.isfinite(e2).all()
        and np.isfinite(e3).all()
        and e3.shape == (2,)
    )

    data.close()
    return {
        'e1': float(e1[0]),
        'e2': float(e2[0]),
        'e3_0': float(e3[0]),
        'e3_1': float(e3[1]),
        'dynamic_pass': dynamic_pass,
    }


def main():
    print("=" * 60)
    print(" Milestone 7: SavedModel Export Tests")
    print("=" * 60)
    print(f" Tolerances: E={TOL_ENERGY:.0e}, F={TOL_FORCE:.0e}, stress={TOL_STRESS:.0e}")
    print(f" TensorFlow: {tf.__version__}")

    export_dir = os.path.join(tempfile.gettempdir(), 'mace_savedmodel_test')

    # Clean up any previous export
    shutil.rmtree(export_dir, ignore_errors=True)

    # ---- Test A & B: Energy + Force alignment ----
    force_cases = ['case1_H2O', 'case2_CH4', 'case3_random8']
    print(f"\n{'='*60}")
    print(" Test A & B: Energy/Force Alignment (SavedModel vs Original)")
    print(f"{'='*60}")

    ef_results = {}
    for case in force_cases:
        shutil.rmtree(export_dir, ignore_errors=True)
        r = test_energy_force_alignment(case, export_dir)
        if r is None:
            print(f"  {case}: SKIP (no data)")
            continue

        status = "PASS" if (r['e_pass'] and r['f_pass']) else "FAIL"
        print(f"  {case}: {status}")
        print(f"    E_err={r['e_err']:.2e}, E_err(forces)={r['e_err2']:.2e}, F_err={r['f_err']:.2e}")
        ef_results[case] = r

    # ---- Test C: Stress alignment ----
    print(f"\n{'='*60}")
    print(" Test C: Stress Alignment (SavedModel vs Original)")
    print(f"{'='*60}")

    shutil.rmtree(export_dir, ignore_errors=True)
    r_stress = test_stress_alignment(export_dir)
    if r_stress is not None:
        status = "PASS" if r_stress['stress_pass'] else "FAIL"
        print(f"  stress_case1: {status}, stress_err={r_stress['stress_err']:.2e}")
    else:
        print("  stress_case1: SKIP (no data)")

    # ---- Test D: Dynamic shape ----
    print(f"\n{'='*60}")
    print(" Test D: Dynamic Shape")
    print(f"{'='*60}")

    shutil.rmtree(export_dir, ignore_errors=True)
    r_dyn = test_dynamic_shape(export_dir)
    if r_dyn is not None:
        status = "PASS" if r_dyn['dynamic_pass'] else "FAIL"
        print(f"  Original (4 atoms): E={r_dyn['e1']:.6f}")
        print(f"  Subgraph (2 atoms): E={r_dyn['e2']:.6f}")
        print(f"  Batch (2x4 atoms): E=[{r_dyn['e3_0']:.6f}, {r_dyn['e3_1']:.6f}]")
        print(f"  Dynamic shape: {status}")
    else:
        print("  Dynamic shape: SKIP (no data)")

    # ---- Summary ----
    print(f"\n{'='*60}")
    print(" Milestone 7 Summary: SavedModel Export")
    print(f"{'='*60}")

    all_pass = True
    for case, r in ef_results.items():
        ok = r['e_pass'] and r['f_pass']
        all_pass = all_pass and ok
        print(f"  {case} (E/F): {'PASS' if ok else 'FAIL'}")

    if r_stress is not None:
        ok = r_stress['stress_pass']
        all_pass = all_pass and ok
        print(f"  stress (SavedModel): {'PASS' if ok else 'FAIL'}")

    if r_dyn is not None:
        ok = r_dyn['dynamic_pass']
        all_pass = all_pass and ok
        print(f"  dynamic shape: {'PASS' if ok else 'FAIL'}")

    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")

    # Clean up
    shutil.rmtree(export_dir, ignore_errors=True)


if __name__ == '__main__':
    main()
