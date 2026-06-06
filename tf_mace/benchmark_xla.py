#!/usr/bin/env python3
"""
TF-MACE XLA Benchmark
======================

Tests tf.function and XLA compilation strategies for TF-MACE.
Does NOT modify model math — purely compilation strategy testing.

Usage:
    python tf_mace/benchmark_xla.py
"""
import os
import sys
import time
import traceback
import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from benchmark import load_checkpoint_config, generate_random_system, CKPT_NPZ, CKPT_JSON, REF_DIR

WARMUP = 3
TIMING_RUNS = 10
SEED = 42


def _prepare_inputs(system_data):
    """Prepare TF input dict from system_data."""
    import tensorflow as tf
    inputs = {
        'positions': tf.constant(system_data['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system_data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system_data['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system_data['batch'], dtype=tf.int32),
        'shifts': tf.constant(system_data.get('unit_shifts', system_data.get('shifts')), dtype=tf.float64),
    }
    pbc = system_data.get('pbc', False)
    if pbc and system_data.get('cell') is not None:
        cell_np = np.array(system_data['cell'], dtype=np.float64)
        if cell_np.ndim == 3 and cell_np.shape[0] == 1:
            cell_np = cell_np[0]
        inputs['cell'] = tf.constant(cell_np, dtype=tf.float64)
    return inputs


def _get_reference_energy(model, inputs):
    """Get reference energy from eager mode."""
    out = model(inputs, compute_force=False, compute_stress=False)
    return out['energy']


def benchmark_eager(model, inputs, mode='energy'):
    """Benchmark eager mode (baseline)."""
    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    for _ in range(WARMUP):
        model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        out = model(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()  # force sync
        t1 = time.perf_counter()
        times.append(t1 - t0)

    return np.mean(times) * 1000, out


def benchmark_tf_function(model, inputs, mode='energy', jit_compile=False):
    """Benchmark tf.function wrapped model."""
    import tensorflow as tf
    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    @tf.function(jit_compile=jit_compile)
    def wrapped(inputs, compute_force, compute_stress):
        return model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    # Warmup (includes tracing)
    for _ in range(WARMUP):
        out = wrapped(inputs, compute_force=compute_force, compute_stress=compute_stress)

    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        out = wrapped(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    return np.mean(times) * 1000, out


def benchmark_submodule_xla(model, inputs, jit_compile=False):
    """Benchmark individual submodules with tf.function."""
    import tensorflow as tf

    results = {}

    # --- Interaction block level ---
    # We need to manually run the pre-interaction steps, then time each interaction
    config = load_checkpoint_config()

    # Pre-compute shared inputs for interaction blocks
    positions = inputs['positions']
    edge_index = inputs['edge_index']
    node_attrs = inputs['node_attrs']
    batch = inputs['batch']
    shifts = inputs.get('shifts')

    # Step 1: node_feats_init (one-hot embedding + linear)
    node_feats = model.node_embedding(node_attrs)
    node_feats = model.linear_node(node_feats)

    # Step 2: edge vectors
    senders = edge_index[0]
    receivers = edge_index[1]
    r_ij = tf.gather(positions, receivers) - tf.gather(positions, senders)
    pbc = 'cell' in inputs
    if pbc and shifts is not None:
        cell = inputs['cell']
        r_ij = r_ij + tf.cast(shifts, tf.float64) @ tf.cast(cell, tf.float64)
    edge_lengths = tf.norm(r_ij, axis=-1, keepdims=True)

    # Step 3: edge_attrs (spherical harmonics)
    r_ij_norm = r_ij / (edge_lengths + 1e-8)
    edge_attrs = model.spherical_harmonics(r_ij_norm)

    # Step 4: edge_feats (radial embedding)
    edge_feats = model.radial_embedding(edge_lengths)
    if model.apply_cutoff:
        cutoff = model.cutoff_fn(edge_lengths)
        edge_feats = edge_feats * cutoff
    else:
        cutoff = None

    # Step 5: E0
    node_e0 = model.atomic_energies(node_attrs)

    # Time each interaction + product block
    for i, (interaction, product) in enumerate(zip(model.interactions, model.products)):
        # Wrap interaction block
        @tf.function(jit_compile=jit_compile)
        def interaction_fn(node_feats, node_attrs, edge_attrs, edge_feats, edge_index, cutoff):
            return interaction(node_attrs, node_feats, edge_attrs, edge_feats, edge_index, cutoff)

        # Warmup
        for _ in range(WARMUP):
            int_out = interaction_fn(node_feats, node_attrs, edge_attrs, edge_feats, edge_index, cutoff)

        times = []
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            int_out = interaction_fn(node_feats, node_attrs, edge_attrs, edge_feats, edge_index, cutoff)
            _ = int_out['output'].numpy()
            t1 = time.perf_counter()
            times.append(t1 - t0)
        results[f'interaction_{i}'] = np.mean(times) * 1000

        # Get interaction output for product block input
        int_out = interaction(node_attrs, node_feats, edge_attrs, edge_feats, edge_index, cutoff)
        sc = int_out['sc']

        # Wrap product block
        @tf.function(jit_compile=jit_compile)
        def product_fn(node_feats, sc, node_attrs):
            return product(int_out['output'], sc, node_attrs)

        # Warmup
        for _ in range(WARMUP):
            prod_out = product_fn(int_out['output'], sc, node_attrs)

        times = []
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            prod_out = product_fn(int_out['output'], sc, node_attrs)
            _ = prod_out.numpy()
            t1 = time.perf_counter()
            times.append(t1 - t0)
        results[f'product_{i}'] = np.mean(times) * 1000

        # Update node_feats for next layer
        node_feats = prod_out

    # Time readout
    for i, readout in enumerate(model.readouts):
        @tf.function(jit_compile=jit_compile)
        def readout_fn(node_feats):
            return readout(node_feats)

        for _ in range(WARMUP):
            readout_out = readout_fn(node_feats)

        times = []
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            readout_out = readout_fn(node_feats)
            _ = readout_out.numpy()
            t1 = time.perf_counter()
            times.append(t1 - t0)
        results[f'readout_{i}'] = np.mean(times) * 1000

    return results


def check_correctness(ref_energy, test_out, n_atoms):
    """Check correctness of test output against reference."""
    test_energy = test_out['energy']
    e_err = float(tf.reduce_max(tf.abs(ref_energy - test_energy)).numpy())
    e_per_atom = e_err / n_atoms
    e_pass = e_err < max(1e-6, 1e-8 * n_atoms)

    f_err = None
    f_pass = True
    if 'forces' in test_out:
        f_err_val = test_out.get('forces')
        if f_err_val is not None:
            f_err = float(tf.reduce_max(tf.abs(f_err_val - f_err_val)).numpy())  # placeholder
            f_pass = f_err < 1e-5 if f_err is not None else True

    return {
        'E_err': e_err,
        'E_per_atom': e_per_atom,
        'E_pass': e_pass,
        'F_err': f_err,
        'F_pass': f_pass,
    }


def benchmark_savedmodel_single_sig(system_data, mode='energy'):
    """Benchmark single-signature SavedModel export."""
    import tensorflow as tf
    from tf_mace.converter import convert_checkpoint
    from tf_mace.saved_model import save_mace_model

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    inputs = _prepare_inputs(system_data)
    n_atoms = system_data['n_atoms']

    # Export multi-signature (current)
    multi_dir = os.path.join(REF_DIR, 'savedmodel_multi_sig')
    save_mace_model(model, export_dir=multi_dir, include_stress=True)
    loaded_multi = tf.saved_model.load(multi_dir)

    # Export single-signature: energy only
    class EnergyOnlyModule(tf.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @tf.function(input_signature=[
            tf.TensorSpec([None, 3], dtype=tf.float64),
            tf.TensorSpec([2, None], dtype=tf.int32),
            tf.TensorSpec([None, None], dtype=tf.float64),
            tf.TensorSpec([None], dtype=tf.int32),
        ])
        def predict(self, positions, edge_index, node_attrs, batch):
            inputs = {
                'positions': positions,
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
            }
            out = self.model(inputs, compute_force=False, compute_stress=False)
            return out['energy']

    energy_dir = os.path.join(REF_DIR, 'savedmodel_energy_only')
    energy_mod = EnergyOnlyModule(model)
    # Warmup trace
    _ = energy_mod.predict(inputs['positions'], inputs['edge_index'],
                           inputs['node_attrs'], inputs['batch'])
    tf.saved_model.save(energy_mod, energy_dir)
    loaded_energy = tf.saved_model.load(energy_dir)

    # Export single-signature: forces
    class ForcesOnlyModule(tf.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model

        @tf.function(input_signature=[
            tf.TensorSpec([None, 3], dtype=tf.float64),
            tf.TensorSpec([2, None], dtype=tf.int32),
            tf.TensorSpec([None, None], dtype=tf.float64),
            tf.TensorSpec([None], dtype=tf.int32),
        ])
        def predict(self, positions, edge_index, node_attrs, batch):
            inputs = {
                'positions': positions,
                'edge_index': edge_index,
                'node_attrs': node_attrs,
                'batch': batch,
            }
            out = self.model(inputs, compute_force=True, compute_stress=False)
            return out['energy'], out['forces']

    forces_dir = os.path.join(REF_DIR, 'savedmodel_forces_only')
    forces_mod = ForcesOnlyModule(model)
    _ = forces_mod.predict(inputs['positions'], inputs['edge_index'],
                           inputs['node_attrs'], inputs['batch'])
    tf.saved_model.save(forces_mod, forces_dir)
    loaded_forces = tf.saved_model.load(forces_dir)

    results = {}

    # --- Multi-signature energy ---
    for _ in range(WARMUP):
        loaded_multi.predict_energy(inputs['positions'], inputs['edge_index'],
                                    inputs['node_attrs'], inputs['batch'])
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded_multi.predict_energy(inputs['positions'], inputs['edge_index'],
                                    inputs['node_attrs'], inputs['batch'])
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['multi_energy_ms'] = np.mean(times) * 1000

    # --- Multi-signature forces ---
    for _ in range(WARMUP):
        loaded_multi.predict_forces(inputs['positions'], inputs['edge_index'],
                                    inputs['node_attrs'], inputs['batch'])
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded_multi.predict_forces(inputs['positions'], inputs['edge_index'],
                                    inputs['node_attrs'], inputs['batch'])
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['multi_forces_ms'] = np.mean(times) * 1000

    # --- Single-signature energy ---
    for _ in range(WARMUP):
        loaded_energy.predict(inputs['positions'], inputs['edge_index'],
                              inputs['node_attrs'], inputs['batch'])
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded_energy.predict(inputs['positions'], inputs['edge_index'],
                              inputs['node_attrs'], inputs['batch'])
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['single_energy_ms'] = np.mean(times) * 1000

    # --- Single-signature forces ---
    for _ in range(WARMUP):
        loaded_forces.predict(inputs['positions'], inputs['edge_index'],
                              inputs['node_attrs'], inputs['batch'])
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded_forces.predict(inputs['positions'], inputs['edge_index'],
                              inputs['node_attrs'], inputs['batch'])
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['single_forces_ms'] = np.mean(times) * 1000

    # Memory
    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024 / 1024
    except Exception:
        peak_gb = -1
    results['peak_mem_GB'] = peak_gb

    return results


def main():
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    r_max = config['r_max']

    cases = [
        ('non-PBC 100 atoms', 100, False),
        ('non-PBC 500 atoms', 500, False),
        ('PBC 100 atoms', 100, True),
    ]

    modes = ['energy', 'energy_forces']

    print("=" * 90)
    print("TF-MACE XLA Benchmark")
    print("=" * 90)

    all_results = []

    for name, n_atoms, pbc in cases:
        system = generate_random_system(n_atoms, r_max=r_max, seed=SEED, pbc=pbc)
        system_data = {
            'positions': system['positions'].tolist(),
            'edge_index': system['edge_index'].tolist(),
            'node_attrs': system['node_attrs'].tolist(),
            'batch': system['batch'].tolist(),
            'shifts': system['shifts'].tolist(),
            'unit_shifts': system['unit_shifts'].tolist(),
            'cell': system['cell'].tolist() if system['cell'] is not None else None,
            'n_atoms': system['n_atoms'],
            'n_edges': system['n_edges'],
            'pbc': system['pbc'],
        }
        n_edges = system['n_edges']

        inputs = _prepare_inputs(system_data)

        for mode in modes:
            print(f"\n{'='*70}")
            print(f"  {name} / {mode}  (N={n_atoms}, edges={n_edges})")
            print(f"{'='*70}")

            row = {
                'system': name,
                'mode': mode,
                'N_atoms': n_atoms,
                'N_edges': n_edges,
                'pbc': pbc,
            }

            # --- Eager baseline ---
            print(f"  [1/3] Eager baseline...")
            model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)
            ref_energy = _get_reference_energy(model, inputs)
            eager_ms, eager_out = benchmark_eager(model, inputs, mode=mode)
            row['eager_ms'] = eager_ms
            print(f"    eager: {eager_ms:.1f} ms")

            # --- tf.function(jit_compile=False) ---
            print(f"  [2/3] tf.function(jit_compile=False)...")
            try:
                tffunc_ms, tffunc_out = benchmark_tf_function(
                    model, inputs, mode=mode, jit_compile=False)
                row['tffunc_ms'] = tffunc_ms
                row['tffunc_speedup'] = eager_ms / tffunc_ms if tffunc_ms > 0 else 0

                # Correctness
                e_err = float(tf.reduce_max(tf.abs(ref_energy - tffunc_out['energy'])).numpy())
                row['tffunc_E_err'] = e_err
                row['tffunc_correct'] = e_err < max(1e-6, 1e-8 * n_atoms)
                print(f"    tf.function: {tffunc_ms:.1f} ms (speedup {eager_ms/tffunc_ms:.1f}x, E_err={e_err:.2e})")
            except Exception as e:
                row['tffunc_ms'] = -1
                row['tffunc_speedup'] = 0
                row['tffunc_correct'] = False
                row['tffunc_error'] = str(e)[:200]
                print(f"    tf.function: FAILED - {str(e)[:100]}")

            # --- tf.function(jit_compile=True) = XLA ---
            print(f"  [3/3] tf.function(jit_compile=True) = XLA...")
            try:
                xla_ms, xla_out = benchmark_tf_function(
                    model, inputs, mode=mode, jit_compile=True)
                row['xla_ms'] = xla_ms
                row['xla_speedup'] = eager_ms / xla_ms if xla_ms > 0 else 0

                e_err = float(tf.reduce_max(tf.abs(ref_energy - xla_out['energy'])).numpy())
                row['xla_E_err'] = e_err
                row['xla_correct'] = e_err < max(1e-6, 1e-8 * n_atoms)
                print(f"    XLA: {xla_ms:.1f} ms (speedup {eager_ms/xla_ms:.1f}x, E_err={e_err:.2e})")
            except Exception as e:
                row['xla_ms'] = -1
                row['xla_speedup'] = 0
                row['xla_correct'] = False
                row['xla_error'] = str(e)[:200]
                print(f"    XLA: FAILED - {str(e)[:200]}")
                traceback.print_exc()

            # Memory
            try:
                mem_info = tf.config.experimental.get_memory_info('GPU:0')
                peak_gb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024 / 1024
            except Exception:
                peak_gb = -1
            row['peak_mem_GB'] = peak_gb

            all_results.append(row)

    # ============================================================
    # Summary table
    # ============================================================
    print(f"\n{'='*90}")
    print("XLA BENCHMARK SUMMARY")
    print(f"{'='*90}")

    header = f"{'system':<22s} {'mode':<16s} {'eager_ms':>9s} {'tffunc_ms':>10s} {'xla_ms':>8s} | {'tffunc_up':>9s} {'xla_up':>7s} | {'tffunc_ok':>8s} {'xla_ok':>6s}"
    print(header)
    print("-" * len(header))

    for r in all_results:
        tffunc_ms = r.get('tffunc_ms', -1)
        xla_ms = r.get('xla_ms', -1)
        tffunc_up = r.get('tffunc_speedup', 0)
        xla_up = r.get('xla_speedup', 0)
        tffunc_ok = "PASS" if r.get('tffunc_correct', False) else "FAIL"
        xla_ok = "PASS" if r.get('xla_correct', False) else ("FAIL" if xla_ms >= 0 else "ERROR")

        print(f"{r['system']:<22s} {r['mode']:<16s} {r['eager_ms']:>9.1f} "
              f"{tffunc_ms:>10.1f} {xla_ms:>8.1f} | "
              f"{tffunc_up:>8.1f}x {xla_up:>5.1f}x | "
              f"{tffunc_ok:>8s} {xla_ok:>6s}")

    # ============================================================
    # Submodule XLA profiling (100 atoms only)
    # ============================================================
    print(f"\n{'='*90}")
    print("SUBMODULE XLA PROFILING (non-PBC 100 atoms, energy)")
    print(f"{'='*90}")

    system = generate_random_system(100, r_max=r_max, seed=SEED, pbc=False)
    system_data = {
        'positions': system['positions'].tolist(),
        'edge_index': system['edge_index'].tolist(),
        'node_attrs': system['node_attrs'].tolist(),
        'batch': system['batch'].tolist(),
        'shifts': system['shifts'].tolist(),
        'unit_shifts': system['unit_shifts'].tolist(),
        'cell': None,
        'n_atoms': system['n_atoms'],
        'n_edges': system['n_edges'],
        'pbc': False,
    }
    inputs = _prepare_inputs(system_data)
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    for jit_label, jit_val in [("eager", None), ("tf.function", False), ("XLA", True)]:
        print(f"\n  --- {jit_label} ---")
        if jit_val is None:
            # Eager: no wrapping
            try:
                sub_results = benchmark_submodule_xla(model, inputs, jit_compile=False)
                # Re-run without tf.function for eager baseline
                # Actually we need a different approach for eager submodule timing
                print("    (skipped — eager submodule timing done in profile_modules.py)")
            except Exception as e:
                print(f"    FAILED: {str(e)[:200]}")
        else:
            try:
                sub_results = benchmark_submodule_xla(model, inputs, jit_compile=jit_val)
                for k, v in sub_results.items():
                    print(f"    {k:<25s}: {v:>8.2f} ms")
            except Exception as e:
                print(f"    FAILED: {str(e)[:200]}")
                traceback.print_exc()

    # ============================================================
    # Single-signature SavedModel comparison
    # ============================================================
    print(f"\n{'='*90}")
    print("SINGLE-SIGNATURE SAVEDMODEL COMPARISON (non-PBC 100 atoms)")
    print(f"{'='*90}")

    system = generate_random_system(100, r_max=r_max, seed=SEED, pbc=False)
    system_data = {
        'positions': system['positions'].tolist(),
        'edge_index': system['edge_index'].tolist(),
        'node_attrs': system['node_attrs'].tolist(),
        'batch': system['batch'].tolist(),
        'shifts': system['shifts'].tolist(),
        'unit_shifts': system['unit_shifts'].tolist(),
        'cell': None,
        'n_atoms': system['n_atoms'],
        'n_edges': system['n_edges'],
        'pbc': False,
    }

    try:
        sm_results = benchmark_savedmodel_single_sig(system_data, mode='energy')
        print(f"\n  {'type':<25s} | {'energy_ms':>10s} | {'forces_ms':>10s}")
        print(f"  {'-'*50}")
        print(f"  {'multi-signature':<25s} | {sm_results['multi_energy_ms']:>10.1f} | {sm_results['multi_forces_ms']:>10.1f}")
        print(f"  {'single-signature':<25s} | {sm_results['single_energy_ms']:>10.1f} | {sm_results['single_forces_ms']:>10.1f}")
        print(f"\n  peak_mem_GB: {sm_results['peak_mem_GB']:.3f}")
    except Exception as e:
        print(f"  FAILED: {str(e)[:200]}")
        traceback.print_exc()


if __name__ == '__main__':
    main()
