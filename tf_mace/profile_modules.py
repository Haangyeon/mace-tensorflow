#!/usr/bin/env python3
"""
TF-MACE Module Profiler
========================

Profiles individual modules of the TF-MACE model to identify
performance bottlenecks (time and memory).

Only measures TensorFlow eager and SavedModel backends.
Does NOT modify any algorithm — purely diagnostic.

Usage:
    python tf_mace/profile_modules.py
"""
import os
import sys
import json
import time
import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from benchmark import load_checkpoint_config, generate_random_system, CKPT_NPZ, CKPT_JSON, REF_DIR

WARMUP = 3
TIMING_RUNS = 10
SEED = 42


def profile_tf_eager(system_data, mode='energy_forces'):
    """Profile TF eager mode, instrumenting each module."""
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint
    from tf_mace.model import MACEEnergyModel

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    # Prepare inputs
    positions = tf.constant(system_data['positions'], dtype=tf.float64)
    edge_index = tf.constant(system_data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(system_data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(system_data['batch'], dtype=tf.int32)
    shifts = tf.constant(system_data.get('unit_shifts', system_data.get('shifts')), dtype=tf.float64)

    inputs = {
        'positions': positions,
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': batch,
        'shifts': shifts,
    }

    pbc = system_data.get('pbc', False)
    if pbc and system_data.get('cell') is not None:
        cell_np = np.array(system_data['cell'], dtype=np.float64)
        if cell_np.ndim == 3 and cell_np.shape[0] == 1:
            cell_np = cell_np[0]
        inputs['cell'] = tf.constant(cell_np, dtype=tf.float64)

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    n_atoms = system_data['n_atoms']
    n_edges = system_data['n_edges']

    # ---- Profile individual modules by calling model with instrumentation ----
    # We'll use a wrapper approach: time each major step of the forward pass

    results = {}

    # Step 1: Edge vectors and lengths
    senders = edge_index[0]
    receivers = edge_index[1]

    # Warmup for edge computation
    for _ in range(WARMUP):
        r_ij = tf.gather(positions, receivers) - tf.gather(positions, senders)
        if pbc and 'shifts' in inputs and 'cell' in inputs:
            cell = inputs['cell']
            r_ij = r_ij + tf.cast(shifts, tf.float64) @ tf.cast(cell, tf.float64)
        edge_lengths = tf.norm(r_ij, axis=-1, keepdims=True)

    times_edge = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        r_ij = tf.gather(positions, receivers) - tf.gather(positions, senders)
        if pbc and 'shifts' in inputs and 'cell' in inputs:
            cell = inputs['cell']
            r_ij = r_ij + tf.cast(shifts, tf.float64) @ tf.cast(cell, tf.float64)
        edge_lengths = tf.norm(r_ij, axis=-1, keepdims=True)
        t1 = time.perf_counter()
        times_edge.append(t1 - t0)
    results['edge_vectors'] = np.mean(times_edge) * 1000

    # Step 2: Spherical harmonics
    from tf_mace.spherical_harmonics import compute_spherical_harmonics_analytic
    # Normalize edge vectors
    r_ij_norm = r_ij / (edge_lengths + 1e-8)
    l_max = config['max_ell']

    for _ in range(WARMUP):
        sh = compute_spherical_harmonics_analytic(r_ij_norm, l_max=l_max)

    times_sh = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        sh = compute_spherical_harmonics_analytic(r_ij_norm, l_max=l_max)
        t1 = time.perf_counter()
        times_sh.append(t1 - t0)
    results['spherical_harmonics'] = np.mean(times_sh) * 1000

    # Step 3: Radial embedding
    from tf_mace.radial import BesselBasis, PolynomialCutoff
    r_max = config['r_max']
    num_bessel = config['num_bessel']
    bessel = BesselBasis(r_max=r_max, num_basis=num_bessel, dtype=tf.float64)
    cutoff_fn = PolynomialCutoff(r_max=r_max, p=config.get('num_polynomial_cutoff', 5), dtype=tf.float64)

    for _ in range(WARMUP):
        bessel_vals = bessel(edge_lengths)
        cutoff_vals = cutoff_fn(edge_lengths)
        edge_feats = bessel_vals * cutoff_vals

    times_radial = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        bessel_vals = bessel(edge_lengths)
        cutoff_vals = cutoff_fn(edge_lengths)
        edge_feats = bessel_vals * cutoff_vals
        t1 = time.perf_counter()
        times_radial.append(t1 - t0)
    results['radial_embedding'] = np.mean(times_radial) * 1000

    # Step 4: Full forward pass timing (for reference)
    for _ in range(WARMUP):
        model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    times_fwd = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        out = model(inputs, compute_force=False, compute_stress=False)
        t1 = time.perf_counter()
        times_fwd.append(t1 - t0)
    results['full_forward_energy'] = np.mean(times_fwd) * 1000

    if compute_force:
        times_force = []
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            out = model(inputs, compute_force=True, compute_stress=False)
            t1 = time.perf_counter()
            times_force.append(t1 - t0)
        results['full_forward_forces'] = np.mean(times_force) * 1000

    if compute_stress:
        times_stress = []
        for _ in range(TIMING_RUNS):
            t0 = time.perf_counter()
            out = model(inputs, compute_force=True, compute_stress=True)
            t1 = time.perf_counter()
            times_stress.append(t1 - t0)
        results['full_forward_stress'] = np.mean(times_stress) * 1000

    # Memory
    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_mb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024
    except:
        peak_mb = -1
    results['peak_mem_GB'] = peak_mb / 1024

    return results


def profile_savedmodel(system_data, mode='energy_forces'):
    """Profile SavedModel mode."""
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint
    from tf_mace.saved_model import save_mace_model

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)
    export_dir = os.path.join(REF_DIR, 'savedmodel_bench')
    save_mace_model(model, export_dir=export_dir, include_stress=True)
    loaded = tf.saved_model.load(export_dir)

    n_edges = system_data['n_edges']
    positions = tf.constant(system_data['positions'], dtype=tf.float64)
    edge_index = tf.constant(system_data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(system_data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(system_data['batch'], dtype=tf.int32)
    shifts = tf.constant(system_data.get('unit_shifts', system_data.get('shifts')), dtype=tf.float64)

    cell_np = system_data.get('cell')
    if cell_np is None:
        cell_np = np.eye(3, dtype=np.float64)
    cell_arr = np.array(cell_np, dtype=np.float64)
    if cell_arr.ndim == 2:
        cell_arr = cell_arr[np.newaxis]
    cell_batch = tf.constant(cell_arr, dtype=tf.float64)

    results = {}

    # Energy
    for _ in range(WARMUP):
        loaded.predict_energy(positions, edge_index, node_attrs, batch)
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded.predict_energy(positions, edge_index, node_attrs, batch)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['savedmodel_energy'] = np.mean(times) * 1000

    # Forces
    for _ in range(WARMUP):
        loaded.predict_forces(positions, edge_index, node_attrs, batch)
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded.predict_forces(positions, edge_index, node_attrs, batch)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['savedmodel_forces'] = np.mean(times) * 1000

    # Stress
    for _ in range(WARMUP):
        loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)
    times = []
    for _ in range(TIMING_RUNS):
        t0 = time.perf_counter()
        loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)
        t1 = time.perf_counter()
        times.append(t1 - t0)
    results['savedmodel_stress'] = np.mean(times) * 1000

    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_mb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024
    except:
        peak_mb = -1
    results['peak_mem_GB'] = peak_mb / 1024

    return results


def main():
    print("=" * 80)
    print("TF-MACE Module Profiler")
    print("=" * 80)

    config = load_checkpoint_config()
    r_max = config['r_max']

    cases = [
        ('non-PBC 500 atoms', lambda: generate_random_system(500, r_max=r_max, seed=SEED, pbc=False)),
        ('non-PBC 1000 atoms', lambda: generate_random_system(1000, r_max=r_max, seed=SEED, pbc=False)),
        ('PBC 500 atoms', lambda: generate_random_system(500, r_max=r_max, seed=SEED, pbc=True)),
    ]

    all_results = []

    for name, gen_fn in cases:
        system = gen_fn()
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

        n_atoms = system['n_atoms']
        n_edges = system['n_edges']
        print(f"\n{'='*60}")
        print(f"  {name}: N={n_atoms}, edges={n_edges}")
        print(f"{'='*60}")

        # TF eager profiling
        print(f"\n  Profiling TF eager...")
        eager_res = profile_tf_eager(system_data, mode='energy_forces')

        fwd_time = eager_res['full_forward_energy']
        force_time = eager_res.get('full_forward_forces', 0)
        stress_time = eager_res.get('full_forward_stress', 0)

        print(f"\n  --- TF Eager Module Breakdown ---")
        print(f"  {'module':<30s} | {'time_ms':>10s} | {'%fwd':>6s}")
        print(f"  {'-'*52}")

        module_times = {
            'edge_vectors': eager_res.get('edge_vectors', 0),
            'spherical_harmonics': eager_res.get('spherical_harmonics', 0),
            'radial_embedding': eager_res.get('radial_embedding', 0),
        }

        for mod, t in module_times.items():
            pct = (t / fwd_time * 100) if fwd_time > 0 else 0
            print(f"  {mod:<30s} | {t:>10.2f} | {pct:>5.1f}%")

        print(f"  {'-'*52}")
        print(f"  {'full_forward (energy)':<30s} | {fwd_time:>10.2f} | {'100.0':>5s}%")
        print(f"  {'full_forward (forces)':<30s} | {force_time:>10.2f} | {force_time/fwd_time*100 if fwd_time > 0 else 0:>5.1f}%")
        print(f"  {'full_forward (stress)':<30s} | {stress_time:>10.2f} | {stress_time/fwd_time*100 if fwd_time > 0 else 0:>5.1f}%")
        print(f"  {'peak_mem_GB':<30s} | {eager_res.get('peak_mem_GB', -1):>10.3f} |")

        # SavedModel profiling
        print(f"\n  Profiling SavedModel...")
        sm_res = profile_savedmodel(system_data, mode='energy_forces_stress')

        print(f"\n  --- SavedModel ---")
        print(f"  {'mode':<30s} | {'time_ms':>10s}")
        print(f"  {'-'*44}")
        print(f"  {'energy':<30s} | {sm_res.get('savedmodel_energy', -1):>10.2f}")
        print(f"  {'forces':<30s} | {sm_res.get('savedmodel_forces', -1):>10.2f}")
        print(f"  {'stress':<30s} | {sm_res.get('savedmodel_stress', -1):>10.2f}")
        print(f"  {'peak_mem_GB':<30s} | {sm_res.get('peak_mem_GB', -1):>10.3f}")

        # Save for CSV
        all_results.append({
            'system': name,
            'N_atoms': n_atoms,
            'N_edges': n_edges,
            'pbc': system['pbc'],
            **{f'eager_{k}': v for k, v in eager_res.items()},
            **{f'sm_{k}': v for k, v in sm_res.items()},
        })

    # Summary
    print(f"\n{'='*80}")
    print("PROFILING SUMMARY")
    print(f"{'='*80}")
    print("\nKey findings:")
    for r in all_results:
        fwd = r.get('eager_full_forward_energy', 0)
        edge_t = r.get('eager_edge_vectors', 0)
        sh_t = r.get('eager_spherical_harmonics', 0)
        rad_t = r.get('eager_radial_embedding', 0)
        measured = edge_t + sh_t + rad_t
        unmeasured = fwd - measured if fwd > 0 else 0
        print(f"  {r['system']}: "
              f"edge={edge_t:.1f}ms ({edge_t/fwd*100:.0f}%), "
              f"SH={sh_t:.1f}ms ({sh_t/fwd*100:.0f}%), "
              f"radial={rad_t:.1f}ms ({rad_t/fwd*100:.0f}%), "
              f"rest={unmeasured:.1f}ms ({unmeasured/fwd*100:.0f}%)")


if __name__ == '__main__':
    main()
