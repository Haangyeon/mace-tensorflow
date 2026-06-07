"""
Milestone 10: Real Dataset Inference Validation
=================================================

Validates TF MACE model inference against PyTorch reference data
for real molecular and crystal structures.

Test categories:
  1. Non-periodic molecules (10 structures)
  2. Periodic crystals (10 structures)
  3. Batch mixed systems (2 batch structures)
  4. SavedModel consistency

Usage:
    python tf_mace/test_real_dataset_inference.py
"""

import os
import sys
import shutil
import tempfile
import glob
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.converter import convert_checkpoint
from tf_mace.saved_model import MACEInferenceModule, save_mace_model

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')
DATASET_DIR = os.path.join(REF_DIR, 'real_dataset')

# Tolerances
TOL_ENERGY = 1e-6
TOL_FORCE_MAX = 1e-5
TOL_STRESS = 1e-4


def load_model():
    """Load TF MACE model from checkpoint."""
    ckpt_path = os.path.join(REF_DIR, 'checkpoint_state_dict.npz')
    config_path = os.path.join(REF_DIR, 'checkpoint_config.json')
    model = convert_checkpoint(ckpt_path, config_path=config_path)
    return model


def is_periodic(data):
    """Check if reference data is for a periodic system."""
    return 'cell' in data and data.get('stress', None) is not None


def build_tf_inputs(data):
    """Build TF input dict from PT reference data.

    For PBC systems: pass unit_shifts as shifts and cell as (3,3) not batched.
    For non-PBC: no shifts, no cell.
    """
    inputs = {
        'positions': tf.constant(data['positions'], dtype=tf.float64),
        'edge_index': tf.constant(data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(data['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(data['batch'], dtype=tf.int32),
    }

    if is_periodic(data):
        # For direct model call: unit_shifts as shifts, cell as (3,3) or (n_graphs,3,3)
        inputs['shifts'] = tf.constant(data['unit_shifts'], dtype=tf.float64)
        cell = data['cell']
        if cell.ndim == 3 and cell.shape[0] == 1:
            # Single graph: squeeze to (3,3)
            inputs['cell'] = tf.constant(cell[0], dtype=tf.float64)
        else:
            # Batch or already (3,3): pass as-is
            inputs['cell'] = tf.constant(cell, dtype=tf.float64)

    return inputs


def run_inference(model, inputs, periodic):
    """Run TF MACE inference (energy + forces, + stress for PBC)."""
    compute_stress = periodic
    result = model(inputs, compute_force=True, compute_stress=compute_stress)
    return result


def compare_results(tf_result, ref_data, periodic):
    """Compare TF results against PT reference. Returns dict of errors."""
    errors = {}

    # Energy comparison
    tf_energy = tf_result['energy'].numpy()
    ref_energy = ref_data['energy']
    errors['E_err_mean'] = float(np.mean(np.abs(tf_energy - ref_energy)))
    errors['E_err_max'] = float(np.max(np.abs(tf_energy - ref_energy)))

    # Forces comparison
    tf_forces = tf_result['forces'].numpy()
    ref_forces = ref_data['forces']
    errors['F_err_mean'] = float(np.mean(np.abs(tf_forces - ref_forces)))
    errors['F_err_max'] = float(np.max(np.abs(tf_forces - ref_forces)))

    # Stress comparison (periodic only)
    if periodic and 'stress' in tf_result:
        tf_stress = tf_result['stress'].numpy()
        ref_stress = ref_data['stress']
        errors['stress_err'] = float(np.max(np.abs(tf_stress - ref_stress)))
    else:
        errors['stress_err'] = None

    return errors


def test_individual_structures(model, dataset_dir, category, n_expected):
    """Test individual structures against PT reference.

    Args:
        model: TF MACEEnergyModel
        dataset_dir: Directory containing pt_result_*.npz files
        category: 'molecule' or 'crystal'
        n_expected: Expected number of structures

    Returns:
        list of (filename, errors_dict, passed_bool)
    """
    if not os.path.isdir(dataset_dir):
        print(f"  Dataset directory not found: {dataset_dir}")
        return []

    # Find files matching the category pattern
    pattern = os.path.join(dataset_dir, f'pt_result_{category}_*.npz')
    files = sorted(glob.glob(pattern))

    if not files:
        # Fallback: try all pt_result_*.npz
        pattern = os.path.join(dataset_dir, 'pt_result_*.npz')
        files = sorted(glob.glob(pattern))

    results = []
    for fpath in files:
        fname = os.path.basename(fpath)
        data = np.load(fpath, allow_pickle=True)
        periodic = is_periodic(data)

        inputs = build_tf_inputs(data)
        tf_result = run_inference(model, inputs, periodic)
        errors = compare_results(tf_result, data, periodic)

        # Check pass/fail
        e_pass = errors['E_err_max'] < TOL_ENERGY
        f_pass = errors['F_err_max'] < TOL_FORCE_MAX
        s_pass = True
        if errors['stress_err'] is not None:
            s_pass = errors['stress_err'] < TOL_STRESS
        passed = e_pass and f_pass and s_pass

        results.append((fname, errors, passed))
        data.close()

    return results


def test_batch_structures(model, dataset_dir):
    """Test batch structures against PT reference.

    Returns:
        list of (filename, errors_dict, passed_bool)
    """
    if not os.path.isdir(dataset_dir):
        print(f"  Dataset directory not found: {dataset_dir}")
        return []

    pattern = os.path.join(dataset_dir, 'pt_result_batch_*.npz')
    files = sorted(glob.glob(pattern))

    results = []
    for fpath in files:
        fname = os.path.basename(fpath)
        data = np.load(fpath, allow_pickle=True)
        periodic = is_periodic(data)

        inputs = build_tf_inputs(data)
        tf_result = run_inference(model, inputs, periodic)
        errors = compare_results(tf_result, data, periodic)

        e_pass = errors['E_err_max'] < TOL_ENERGY
        f_pass = errors['F_err_max'] < TOL_FORCE_MAX
        s_pass = True
        if errors['stress_err'] is not None:
            s_pass = errors['stress_err'] < TOL_STRESS
        passed = e_pass and f_pass and s_pass

        results.append((fname, errors, passed))
        data.close()

    return results


def test_savedmodel_consistency(model, dataset_dir):
    """Test SavedModel export consistency with direct model output.

    For each structure:
      1. Run direct model inference
      2. Export as SavedModel
      3. Load and run predict_energy, predict_forces, predict_stress
      4. Compare SavedModel output with direct model output

    Returns:
        list of (filename, errors_dict, passed_bool)
    """
    if not os.path.isdir(dataset_dir):
        print(f"  Dataset directory not found: {dataset_dir}")
        return []

    export_dir = os.path.join(tempfile.gettempdir(), 'mace_real_dataset_savedmodel')
    shutil.rmtree(export_dir, ignore_errors=True)

    # Collect all test files
    all_files = sorted(glob.glob(os.path.join(dataset_dir, 'pt_result_*.npz')))

    results = []
    for fpath in all_files:
        fname = os.path.basename(fpath)
        data = np.load(fpath, allow_pickle=True)
        periodic = is_periodic(data)

        inputs = build_tf_inputs(data)

        # Direct model inference
        tf_result = run_inference(model, inputs, periodic)
        direct_energy = tf_result['energy'].numpy()
        direct_forces = tf_result['forces'].numpy()
        direct_stress = tf_result.get('stress', None)
        if direct_stress is not None:
            direct_stress = direct_stress.numpy()

        # Export SavedModel
        shutil.rmtree(export_dir, ignore_errors=True)
        save_mace_model(model, export_dir, include_stress=periodic)
        loaded = tf.saved_model.load(export_dir)

        positions = inputs['positions']
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = inputs['batch']

        errors = {}

        if periodic:
            shifts = inputs['shifts']
            cell_input = inputs['cell']
            # For SavedModel predict_stress, cell must be (n_graphs, 3, 3)
            n_graphs = int(np.max(data['batch']) + 1)
            cell_raw = data['cell']
            if cell_raw.ndim == 2:
                cell_sm = tf.constant(cell_raw[np.newaxis], dtype=tf.float64)
            else:
                cell_sm = tf.constant(cell_raw, dtype=tf.float64)

            sm_energy, sm_forces, sm_stress, sm_virials = loaded.predict_stress(
                positions, edge_index, node_attrs, batch, shifts, cell_sm
            )
            sm_energy = sm_energy.numpy()
            sm_forces = sm_forces.numpy()
            sm_stress = sm_stress.numpy()

            if direct_stress is not None:
                errors['stress_err'] = float(np.max(np.abs(sm_stress - direct_stress)))
        else:
            sm_energy, sm_forces = loaded.predict_forces(
                positions, edge_index, node_attrs, batch
            )
            sm_energy = sm_energy.numpy()
            sm_forces = sm_forces.numpy()

        errors['E_err_max'] = float(np.max(np.abs(sm_energy - direct_energy)))
        errors['F_err_max'] = float(np.max(np.abs(sm_forces - direct_forces)))

        e_pass = errors['E_err_max'] < TOL_ENERGY
        f_pass = errors['F_err_max'] < TOL_FORCE_MAX
        s_pass = True
        if 'stress_err' in errors:
            s_pass = errors['stress_err'] < TOL_STRESS
        passed = e_pass and f_pass and s_pass

        results.append((fname, errors, passed))
        data.close()

    shutil.rmtree(export_dir, ignore_errors=True)
    return results


def aggregate_results(results, category_name):
    """Aggregate per-structure results into a summary row.

    Returns dict with: N_structures, E_err_mean, E_err_max, F_err_mean,
                       F_err_max, stress_err, Status
    """
    if not results:
        return {
            'Dataset': category_name,
            'N_structures': 0,
            'E_err_mean': float('nan'),
            'E_err_max': float('nan'),
            'F_err_mean': float('nan'),
            'F_err_max': float('nan'),
            'stress_err': float('nan'),
            'Status': 'SKIP',
        }

    n = len(results)
    e_errs_mean = [r[1].get('E_err_mean', r[1].get('E_err_max', 0)) for r in results]
    e_errs_max = [r[1].get('E_err_max', 0) for r in results]
    f_errs_mean = [r[1].get('F_err_mean', r[1].get('F_err_max', 0)) for r in results]
    f_errs_max = [r[1].get('F_err_max', 0) for r in results]
    stress_errs = [r[1]['stress_err'] for r in results if r[1].get('stress_err', None) is not None]

    all_passed = all(r[2] for r in results)

    return {
        'Dataset': category_name,
        'N_structures': n,
        'E_err_mean': float(np.mean(e_errs_mean)),
        'E_err_max': float(np.max(e_errs_max)),
        'F_err_mean': float(np.mean(f_errs_mean)),
        'F_err_max': float(np.max(f_errs_max)),
        'stress_err': float(np.max(stress_errs)) if stress_errs else float('nan'),
        'Status': 'PASS' if all_passed else 'FAIL',
    }


def print_validation_table(rows):
    """Print the validation results table."""
    header = (
        f"| {'Dataset':<25} | {'N_structures':>12} | {'E_err_mean':>11} | "
        f"{'E_err_max':>10} | {'F_err_mean':>11} | {'F_err_max':>10} | "
        f"{'stress_err':>11} | {'Status':>6} |"
    )
    sep = (
        f"|{'-'*27}|{'-'*14}|{'-'*13}|{'-'*12}|{'-'*13}|{'-'*12}|"
        f"{'-'*13}|{'-'*8}|"
    )

    print(sep)
    print(header)
    print(sep)

    for row in rows:
        stress_str = (f"{row['stress_err']:.2e}"
                      if not np.isnan(row['stress_err']) else "N/A")
        print(
            f"| {row['Dataset']:<25} | {row['N_structures']:>12} | "
            f"{row['E_err_mean']:>11.2e} | {row['E_err_max']:>10.2e} | "
            f"{row['F_err_mean']:>11.2e} | {row['F_err_max']:>10.2e} | "
            f"{stress_str:>11} | {row['Status']:>6} |"
        )

    print(sep)


def main():
    print("=" * 70)
    print(" Milestone 10: Real Dataset Inference Validation")
    print("=" * 70)
    print(f" Tolerances: E < {TOL_ENERGY:.0e}, F_max < {TOL_FORCE_MAX:.0e}, "
          f"stress < {TOL_STRESS:.0e}")
    print(f" TensorFlow: {tf.__version__}")
    print(f" Dataset dir: {DATASET_DIR}")

    # ---- Load model ----
    print("\nLoading TF MACE model from checkpoint...")
    model = load_model()
    print("Model loaded successfully.")

    all_pass = True
    table_rows = []

    # ---- 1. Non-periodic molecules ----
    print(f"\n{'='*70}")
    print(" Test 1: Non-periodic Molecules (10 structures)")
    print(f"{'='*70}")

    mol_results = test_individual_structures(model, DATASET_DIR, 'mol', 10)
    for fname, errors, passed in mol_results:
        status = "PASS" if passed else "FAIL"
        print(f"  {fname}: {status}  "
              f"E_max={errors['E_err_max']:.2e}  F_max={errors['F_err_max']:.2e}")
        if not passed:
            all_pass = False

    mol_summary = aggregate_results(mol_results, "Non-periodic molecules")
    table_rows.append(mol_summary)
    if mol_summary['Status'] == 'FAIL':
        all_pass = False

    # ---- 2. Periodic crystals ----
    print(f"\n{'='*70}")
    print(" Test 2: Periodic Crystals (10 structures)")
    print(f"{'='*70}")

    crystal_results = test_individual_structures(model, DATASET_DIR, 'cry', 10)
    for fname, errors, passed in crystal_results:
        status = "PASS" if passed else "FAIL"
        stress_str = (f"  stress={errors['stress_err']:.2e}"
                      if errors['stress_err'] is not None else "")
        print(f"  {fname}: {status}  "
              f"E_max={errors['E_err_max']:.2e}  F_max={errors['F_err_max']:.2e}"
              f"{stress_str}")
        if not passed:
            all_pass = False

    crystal_summary = aggregate_results(crystal_results, "Periodic crystals")
    table_rows.append(crystal_summary)
    if crystal_summary['Status'] == 'FAIL':
        all_pass = False

    # ---- 3. Batch mixed systems ----
    print(f"\n{'='*70}")
    print(" Test 3: Batch Mixed Systems (2 batch structures)")
    print(f"{'='*70}")

    batch_results = test_batch_structures(model, DATASET_DIR)
    for fname, errors, passed in batch_results:
        status = "PASS" if passed else "FAIL"
        stress_str = (f"  stress={errors['stress_err']:.2e}"
                      if errors['stress_err'] is not None else "")
        print(f"  {fname}: {status}  "
              f"E_max={errors['E_err_max']:.2e}  F_max={errors['F_err_max']:.2e}"
              f"{stress_str}")
        if not passed:
            all_pass = False

    batch_summary = aggregate_results(batch_results, "Batch mixed systems")
    table_rows.append(batch_summary)
    if batch_summary['Status'] == 'FAIL':
        all_pass = False

    # ---- 4. SavedModel consistency ----
    print(f"\n{'='*70}")
    print(" Test 4: SavedModel Consistency")
    print(f"{'='*70}")

    sm_results = test_savedmodel_consistency(model, DATASET_DIR)
    for fname, errors, passed in sm_results:
        status = "PASS" if passed else "FAIL"
        stress_str = ""
        if 'stress_err' in errors:
            stress_str = f"  stress={errors['stress_err']:.2e}"
        print(f"  {fname}: {status}  "
              f"E_max={errors['E_err_max']:.2e}  F_max={errors['F_err_max']:.2e}"
              f"{stress_str}")
        if not passed:
            all_pass = False

    sm_summary = aggregate_results(sm_results, "SavedModel consistency")
    table_rows.append(sm_summary)
    if sm_summary['Status'] == 'FAIL':
        all_pass = False

    # ---- Validation Table ----
    print(f"\n{'='*70}")
    print(" Validation Summary Table")
    print(f"{'='*70}")
    print_validation_table(table_rows)

    # ---- Final result ----
    print(f"\n  Overall: {'ALL PASS' if all_pass else 'SOME FAILED'}")

    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
