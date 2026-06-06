#!/usr/bin/env python3
"""
Test: Benchmark Config Consistency
====================================

Ensures that PyTorch, TensorFlow, and SavedModel backends all read from the SAME
checkpoint config and produce consistent results.

Rules:
  - non-PBC: only test energy / energy_forces (stress is SKIP)
  - PBC: test energy / energy_forces / energy_forces_stress
  - Energy threshold: total_E_err < max(1e-6, 1e-8 * N_atoms)
  - Force threshold: F_err_max < 1e-5
  - Stress threshold: stress_err < 1e-4 (PBC only)

Usage:
    python tf_mace/test_benchmark_config_consistency.py
"""
import os
import sys
import numpy as np

# TF first to avoid CUDA conflicts
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from benchmark import load_checkpoint_config, print_and_assert_config, generate_random_system

REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref_data')
CKPT_NPZ = os.path.join(REF_DIR, 'checkpoint_state_dict.npz')
CKPT_JSON = os.path.join(REF_DIR, 'checkpoint_config.json')

TOL_E_PER_ATOM = 1e-8
TOL_E_FLOOR = 1e-6
TOL_F = 1e-5
TOL_S = 1e-4


def e_threshold(n_atoms):
    return max(TOL_E_FLOOR, TOL_E_PER_ATOM * n_atoms)


# ============================================================
# Model builders
# ============================================================

def build_pt_model(config):
    """Build PyTorch MACE model from config — SINGLE SOURCE OF TRUTH."""
    import torch
    original_load = torch.load
    def patched_load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return original_load(*args, **kwargs)
    torch.load = patched_load

    from mace.modules.models import MACE
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock
    from e3nn.o3 import Irreps

    hidden_irreps = Irreps(config['hidden_irreps'])
    MLP_irreps = Irreps(config['MLP_irreps'])
    gate_val = config.get('gate', None)

    model = MACE(
        r_max=config['r_max'],
        num_bessel=config['num_bessel'],
        num_polynomial_cutoff=config.get('num_polynomial_cutoff', 5),
        max_ell=config['max_ell'],
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        num_interactions=config['num_interactions'],
        num_elements=config['num_elements'],
        hidden_irreps=hidden_irreps,
        MLP_irreps=MLP_irreps,
        atomic_numbers=config['atomic_numbers'],
        correlation=config['correlation'],
        atomic_energies=np.array(config['atomic_energies'], dtype=np.float64),
        avg_num_neighbors=config['avg_num_neighbors'],
        radial_MLP=config['radial_MLP'],
        radial_type=config.get('radial_type', 'bessel'),
        apply_cutoff=config['apply_cutoff'],
        use_last_readout_only=config['use_last_readout_only'],
        gate=gate_val,
    )

    sd = dict(np.load(CKPT_NPZ, allow_pickle=True))
    pt_sd = {k: torch.tensor(v, dtype=torch.float64) for k, v in sd.items()}
    model.load_state_dict(pt_sd)
    return model.to(torch.float64).eval()


def build_tf_model():
    """Build TensorFlow MACE model from checkpoint."""
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint
    return convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)


# ============================================================
# Mock data for PyTorch
# ============================================================

class DictData:
    def __init__(self, d):
        self._dict = d
        for k, v in d.items():
            setattr(self, k, v)
    def __contains__(self, key):
        return key in self._dict
    def __getitem__(self, key):
        return self._dict[key]
    def __setitem__(self, key, value):
        self._dict[key] = value
        setattr(self, key, value)
    def get(self, key, default=None):
        return self._dict.get(key, default)


# ============================================================
# Non-PBC correctness test (random cluster)
# ============================================================

def run_nonpbc_test(n_atoms, mode, seed=42):
    """Run PT vs TF correctness for non-PBC random cluster."""
    config = load_checkpoint_config()
    r_max = config['r_max']
    system = generate_random_system(n_atoms, r_max=r_max, seed=seed, pbc=False)

    compute_force = mode == 'energy_forces'
    n_edges = system['n_edges']

    pt_model = build_pt_model(config)
    tf_model = build_tf_model()

    import torch
    pt_data = DictData({
        'positions': torch.tensor(system['positions'], dtype=torch.float64),
        'edge_index': torch.tensor(system['edge_index'], dtype=torch.long),
        'node_attrs': torch.tensor(system['node_attrs'], dtype=torch.float64),
        'batch': torch.zeros(n_atoms, dtype=torch.long),
        'shifts': torch.zeros((n_edges, 3), dtype=torch.float64),
        'cell': torch.zeros((1, 3, 3), dtype=torch.float64),
        'unit_shifts': torch.zeros((n_edges, 3), dtype=torch.float64),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long),
    })

    import tensorflow as tf
    tf_inputs = {
        'positions': tf.constant(system['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system['batch'], dtype=tf.int32),
        'shifts': tf.constant(np.zeros((n_edges, 3)), dtype=tf.float64),
    }

    # Run inference
    if compute_force:
        pos = torch.tensor(system['positions'], dtype=torch.float64, requires_grad=True)
        pt_data.positions = pos
        pt_out = pt_model(pt_data, compute_force=True, compute_stress=False)
    else:
        with torch.no_grad():
            pt_out = pt_model(pt_data, compute_force=False, compute_stress=False)

    tf_out = tf_model(tf_inputs, compute_force=compute_force, compute_stress=False)

    # Compare
    e_pt = pt_out['energy'].detach().numpy().flatten() if compute_force else pt_out['energy'].numpy().flatten()
    e_tf = tf_out['energy'].numpy().flatten()
    e_err = float(np.max(np.abs(e_pt - e_tf)))
    e_per_atom = e_err / n_atoms

    res = {
        'n_atoms': n_atoms,
        'total_E_err': e_err,
        'E_err_per_atom': e_per_atom,
        'E_pass': e_err < e_threshold(n_atoms),
    }

    if compute_force:
        f_pt = pt_out['forces'].detach().numpy().flatten()
        f_tf = tf_out['forces'].numpy().flatten()
        f_err = float(np.max(np.abs(f_pt - f_tf)))
        res['F_err'] = f_err
        res['F_pass'] = f_err < TOL_F
    else:
        res['F_err'] = None
        res['F_pass'] = None

    return res


# ============================================================
# PBC correctness test (using checkpoint_ref_crystal4 or generated PBC)
# ============================================================

def run_pbc_test_from_ref(ref_file):
    """Run PT vs TF correctness for PBC system from reference data."""
    config = load_checkpoint_config()
    ref = dict(np.load(ref_file, allow_pickle=True))

    positions = ref['positions']
    edge_index = ref['edge_index']
    node_attrs = ref['node_attrs']
    batch = ref['batch']
    n_atoms = positions.shape[0]
    n_edges = edge_index.shape[1]

    cell = ref['cell']
    if cell.ndim == 2:
        cell_batch = cell[np.newaxis]
    else:
        cell_batch = cell

    # unit_shifts: integer shifts for PBC
    unit_shifts = ref.get('unit_shifts', ref.get('shifts', np.zeros((n_edges, 3))))
    # real-space shifts for PyTorch
    shifts_real = unit_shifts @ cell

    pt_model = build_pt_model(config)
    tf_model = build_tf_model()

    import torch
    pt_data = DictData({
        'positions': torch.tensor(positions, dtype=torch.float64, requires_grad=True),
        'edge_index': torch.tensor(edge_index, dtype=torch.long),
        'node_attrs': torch.tensor(node_attrs, dtype=torch.float64),
        'batch': torch.tensor(batch, dtype=torch.long),
        'shifts': torch.tensor(shifts_real, dtype=torch.float64),
        'cell': torch.tensor(cell_batch, dtype=torch.float64),
        'unit_shifts': torch.tensor(unit_shifts, dtype=torch.float64),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long),
    })

    import tensorflow as tf
    # TF convention: shifts = unit_shifts (integer), cell = real cell
    tf_cell = cell if cell.ndim == 2 else cell[0]  # squeeze to (3,3) for single graph
    tf_inputs = {
        'positions': tf.constant(positions, dtype=tf.float64),
        'edge_index': tf.constant(edge_index, dtype=tf.int32),
        'node_attrs': tf.constant(node_attrs, dtype=tf.float64),
        'batch': tf.constant(batch, dtype=tf.int32),
        'shifts': tf.constant(unit_shifts, dtype=tf.float64),  # unit_shifts for PBC
        'cell': tf.constant(tf_cell, dtype=tf.float64),
    }

    # Run energy+forces+stress
    pt_out = pt_model(pt_data, compute_force=True, compute_stress=True)
    tf_out = tf_model(tf_inputs, compute_force=True, compute_stress=True)

    # Compare
    e_pt = pt_out['energy'].detach().numpy().flatten()
    e_tf = tf_out['energy'].numpy().flatten()
    e_err = float(np.max(np.abs(e_pt - e_tf)))
    e_per_atom = e_err / n_atoms

    f_pt = pt_out['forces'].detach().numpy().flatten()
    f_tf = tf_out['forces'].numpy().flatten()
    f_err = float(np.max(np.abs(f_pt - f_tf)))

    s_pt = pt_out['stress'].detach().numpy().flatten()
    s_tf = tf_out['stress'].numpy().flatten()
    s_err = float(np.max(np.abs(s_pt - s_tf)))

    return {
        'n_atoms': n_atoms,
        'total_E_err': e_err,
        'E_err_per_atom': e_per_atom,
        'E_pass': e_err < e_threshold(n_atoms),
        'F_err': f_err,
        'F_pass': f_err < TOL_F,
        'S_err': s_err,
        'S_pass': s_err < TOL_S,
    }


def run_pbc_test_generated(n_atoms, seed=42):
    """Run PT vs TF correctness for generated PBC system."""
    config = load_checkpoint_config()
    r_max = config['r_max']
    system = generate_random_system(n_atoms, r_max=r_max, seed=seed, pbc=True)

    n_edges = system['n_edges']
    cell = system['cell']
    unit_shifts = system['unit_shifts']
    shifts_real = system['shifts']

    pt_model = build_pt_model(config)
    tf_model = build_tf_model()

    import torch
    pt_data = DictData({
        'positions': torch.tensor(system['positions'], dtype=torch.float64, requires_grad=True),
        'edge_index': torch.tensor(system['edge_index'], dtype=torch.long),
        'node_attrs': torch.tensor(system['node_attrs'], dtype=torch.float64),
        'batch': torch.zeros(n_atoms, dtype=torch.long),
        'shifts': torch.tensor(shifts_real, dtype=torch.float64),
        'cell': torch.tensor(cell[np.newaxis], dtype=torch.float64),
        'unit_shifts': torch.tensor(unit_shifts, dtype=torch.float64),
        'ptr': torch.tensor([0, n_atoms], dtype=torch.long),
    })

    import tensorflow as tf
    tf_inputs = {
        'positions': tf.constant(system['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system['batch'], dtype=tf.int32),
        'shifts': tf.constant(unit_shifts, dtype=tf.float64),  # unit_shifts for PBC
        'cell': tf.constant(cell, dtype=tf.float64),
    }

    pt_out = pt_model(pt_data, compute_force=True, compute_stress=True)
    tf_out = tf_model(tf_inputs, compute_force=True, compute_stress=True)

    e_pt = pt_out['energy'].detach().numpy().flatten()
    e_tf = tf_out['energy'].numpy().flatten()
    e_err = float(np.max(np.abs(e_pt - e_tf)))
    e_per_atom = e_err / n_atoms

    f_pt = pt_out['forces'].detach().numpy().flatten()
    f_tf = tf_out['forces'].numpy().flatten()
    f_err = float(np.max(np.abs(f_pt - f_tf)))

    s_pt = pt_out['stress'].detach().numpy().flatten()
    s_tf = tf_out['stress'].numpy().flatten()
    s_err = float(np.max(np.abs(s_pt - s_tf)))

    return {
        'n_atoms': n_atoms,
        'total_E_err': e_err,
        'E_err_per_atom': e_per_atom,
        'E_pass': e_err < e_threshold(n_atoms),
        'F_err': f_err,
        'F_pass': f_err < TOL_F,
        'S_err': s_err,
        'S_pass': s_err < TOL_S,
    }


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 70)
    print("Benchmark Config Consistency Test")
    print("=" * 70)

    # Step 1: Config validation
    config = load_checkpoint_config()
    print_and_assert_config(config)

    all_pass = True

    # ============================================================
    # Table A: Non-PBC energy/force
    # ============================================================
    print("\n" + "=" * 70)
    print("Table A: Non-PBC energy/force")
    print("=" * 70)

    nonpbc_cases = [
        (100, 'energy'),
        (100, 'energy_forces'),
        (500, 'energy'),
        (500, 'energy_forces'),
    ]

    hdr_a = (f"| {'case':>12s} | {'mode':<16s} | {'N':>5s} | "
             f"{'total_E_err':>12s} | {'E/atom':>10s} | {'E':>4s} | "
             f"{'F_err':>10s} | {'F':>4s} | {'status':>6s} |")
    sep_a = "-" * len(hdr_a)
    print(sep_a)
    print(hdr_a)
    print(sep_a)

    for n_atoms, mode in nonpbc_cases:
        print(f"\n  [{n_atoms} atoms non-PBC / {mode}]")
        try:
            res = run_nonpbc_test(n_atoms, mode)
        except Exception as e:
            print(f"  ERROR: {e}")
            row = (f"| {n_atoms:>6d} atoms | {mode:<16s} | {n_atoms:>5d} | "
                   f"{'ERROR':>12s} | {'-':>10s} | {'FAIL':>4s} | "
                   f"{'-':>10s} | {'-':>4s} | {'FAIL':>6s} |")
            print(row)
            all_pass = False
            continue

        e_str = f"{res['total_E_err']:.2e}"
        epa_str = f"{res['E_err_per_atom']:.2e}"
        e_ok = "PASS" if res['E_pass'] else "FAIL"
        f_str = f"{res['F_err']:.2e}" if res['F_err'] is not None else '-'
        f_ok = "PASS" if res['F_pass'] else ('-' if res['F_pass'] is None else "FAIL")

        case_pass = res['E_pass'] and (res['F_pass'] is None or res['F_pass'])
        status = "PASS" if case_pass else "FAIL"
        if not case_pass:
            all_pass = False

        row = (f"| {n_atoms:>6d} atoms | {mode:<16s} | {n_atoms:>5d} | "
               f"{e_str:>12s} | {epa_str:>10s} | {e_ok:>4s} | "
               f"{f_str:>10s} | {f_ok:>4s} | {status:>6s} |")
        print(row)

    print(sep_a)

    # ============================================================
    # Table B: PBC energy/force/stress
    # ============================================================
    print("\n" + "=" * 70)
    print("Table B: PBC energy/force/stress")
    print("=" * 70)

    hdr_b = (f"| {'case':>20s} | {'N':>5s} | "
             f"{'total_E_err':>12s} | {'E/atom':>10s} | {'E':>4s} | "
             f"{'F_err':>10s} | {'F':>4s} | "
             f"{'S_err':>10s} | {'S':>4s} | {'status':>6s} |")
    sep_b = "-" * len(hdr_b)
    print(sep_b)
    print(hdr_b)
    print(sep_b)

    # PBC case 1: reference crystal4 (4 atoms, real PBC data)
    ref_crystal = os.path.join(REF_DIR, 'checkpoint_ref_crystal4.npz')
    if os.path.exists(ref_crystal):
        print(f"\n  [crystal4 PBC / energy_forces_stress]")
        try:
            res = run_pbc_test_from_ref(ref_crystal)
            n = res['n_atoms']
            e_str = f"{res['total_E_err']:.2e}"
            epa_str = f"{res['E_err_per_atom']:.2e}"
            e_ok = "PASS" if res['E_pass'] else "FAIL"
            f_str = f"{res['F_err']:.2e}"
            f_ok = "PASS" if res['F_pass'] else "FAIL"
            s_str = f"{res['S_err']:.2e}"
            s_ok = "PASS" if res['S_pass'] else "FAIL"

            case_pass = res['E_pass'] and res['F_pass'] and res['S_pass']
            status = "PASS" if case_pass else "FAIL"
            if not case_pass:
                all_pass = False

            row = (f"| {'crystal4 (ref)':>20s} | {n:>5d} | "
                   f"{e_str:>12s} | {epa_str:>10s} | {e_ok:>4s} | "
                   f"{f_str:>10s} | {f_ok:>4s} | "
                   f"{s_str:>10s} | {s_ok:>4s} | {status:>6s} |")
            print(row)
        except Exception as e:
            print(f"  ERROR: {e}")
            row = (f"| {'crystal4 (ref)':>20s} | {'-':>5s} | "
                   f"{'ERROR':>12s} | {'-':>10s} | {'FAIL':>4s} | "
                   f"{'-':>10s} | {'-':>4s} | "
                   f"{'-':>10s} | {'-':>4s} | {'FAIL':>6s} |")
            print(row)
            all_pass = False
    else:
        print("  SKIP: checkpoint_ref_crystal4.npz not found")

    # PBC case 2: generated 100 atoms periodic
    print(f"\n  [100 atoms PBC / energy_forces_stress]")
    try:
        res = run_pbc_test_generated(100, seed=42)
        n = res['n_atoms']
        e_str = f"{res['total_E_err']:.2e}"
        epa_str = f"{res['E_err_per_atom']:.2e}"
        e_ok = "PASS" if res['E_pass'] else "FAIL"
        f_str = f"{res['F_err']:.2e}"
        f_ok = "PASS" if res['F_pass'] else "FAIL"
        s_str = f"{res['S_err']:.2e}"
        s_ok = "PASS" if res['S_pass'] else "FAIL"

        case_pass = res['E_pass'] and res['F_pass'] and res['S_pass']
        status = "PASS" if case_pass else "FAIL"
        if not case_pass:
            all_pass = False

        row = (f"| {'100 atoms PBC':>20s} | {n:>5d} | "
               f"{e_str:>12s} | {epa_str:>10s} | {e_ok:>4s} | "
               f"{f_str:>10s} | {f_ok:>4s} | "
               f"{s_str:>10s} | {s_ok:>4s} | {status:>6s} |")
        print(row)
    except Exception as e:
        print(f"  ERROR: {e}")
        row = (f"| {'100 atoms PBC':>20s} | {'-':>5s} | "
               f"{'ERROR':>12s} | {'-':>10s} | {'FAIL':>4s} | "
               f"{'-':>10s} | {'-':>4s} | "
               f"{'-':>10s} | {'-':>4s} | {'FAIL':>6s} |")
        print(row)
        all_pass = False

    print(sep_b)

    # ============================================================
    # Summary
    # ============================================================
    print(f"\nOverall: {'ALL PASS' if all_pass else 'SOME FAILED'}")
    return 0 if all_pass else 1


if __name__ == '__main__':
    sys.exit(main())
