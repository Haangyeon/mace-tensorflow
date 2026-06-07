#!/usr/bin/env python3
"""
TF-MACE Memory Scaling Benchmark
================================

Focus: GPU memory usage and maximum runnable system size across backends.

Backends tested:
  1. PyTorch
  2. TensorFlow eager
  3. TensorFlow XLA (jit_compile=True)
  4. SavedModel

Test matrix:
  - Atom counts: 100, 500, 1000, 2000, 3000, 5000, 8000, 10000
  - PBC / non-PBC
  - Modes: energy, energy_forces, energy_forces_stress (PBC only)

Each backend runs in an isolated subprocess to avoid CUDA context pollution.

Outputs:
  - benchmark_memory_results.csv   — per-case memory data
  - benchmark_max_size.csv         — maximum N_atoms per backend/mode/pbc
  - Console summary tables

Usage:
    python tf_mace/benchmark_memory_scaling.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile
import time

import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from benchmark import (
    load_checkpoint_config, generate_random_system,
    CKPT_NPZ, CKPT_JSON, REF_DIR, e_threshold,
)

TOL_E_PER_ATOM = 1e-8
TOL_E_FLOOR = 1e-6
TOL_F = 1e-5
TOL_S = 1e-4

# Fixed atom sizes for scaling test
ATOM_SIZES = [100, 500, 1000, 2000, 3000, 5000, 8000, 10000]

# Binary search bounds for max-size search
MAX_SEARCH_LO = 100
MAX_SEARCH_HI = 50000
GPU_TOTAL_GB = 6.0  # RTX 3060 Laptop
SAFETY_MARGIN_GB = 0.5

SEED = 42
WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_memory_worker.py')

BACKENDS = ['pytorch', 'tensorflow_eager', 'tensorflow_xla', 'savedmodel']


def _make_system_data(system):
    """Convert system dict to JSON-serializable dict."""
    return {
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


def run_worker(backend, system_data, mode, timeout=600):
    """Run memory worker subprocess, return parsed result dict."""
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [sys.executable, WORKER_SCRIPT, backend, tmp_path, mode],
            capture_output=True, text=True, timeout=timeout,
            cwd=os.path.dirname(os.path.abspath(__file__)),
        )
        lines = proc.stdout.strip().split('\n')
        if not lines or not lines[-1].strip():
            return {'status': 'ERROR', 'error': f'no output. stderr: {proc.stderr[-500:]}'}
        result = json.loads(lines[-1])
        return result
    except subprocess.TimeoutExpired:
        return {'status': 'ERROR', 'error': 'TIMEOUT'}
    except json.JSONDecodeError as exc:
        return {'status': 'ERROR', 'error': f'JSON parse error: {exc}'}
    except Exception as exc:
        return {'status': 'ERROR', 'error': str(exc)[:500]}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def check_correctness(result, pt_result, n_atoms, mode, pbc):
    """Check correctness against PyTorch reference. Returns (pass, e_err, f_err, s_err)."""
    if pt_result is None or result.get('status') != 'OK':
        return 'N/A', None, None, None

    e_pass = f_pass = s_pass = True
    e_err_val = f_err_val = s_err_val = 0.0

    pt_e = np.array(pt_result.get('energy', []))
    tf_e = np.array(result.get('energy', []))
    if len(pt_e) > 0 and len(tf_e) > 0:
        e_err_val = float(np.max(np.abs(pt_e - tf_e)))
        e_pass = e_err_val < e_threshold(n_atoms)

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    if compute_force and 'forces' in result and 'forces' in pt_result:
        f_err_val = float(np.max(np.abs(np.array(result['forces']) - np.array(pt_result['forces']))))
        f_pass = f_err_val < TOL_F

    compute_stress = mode == 'energy_forces_stress'
    if compute_stress and pbc and 'stress' in result and 'stress' in pt_result:
        s_err_val = float(np.max(np.abs(np.array(result['stress']) - np.array(pt_result['stress']))))
        s_pass = s_err_val < TOL_S

    overall = 'PASS' if (e_pass and f_pass and s_pass) else 'FAIL'
    return overall, e_err_val, f_err_val, s_err_val


# ==================================================================
# Task 1: Fixed-size memory scaling
# ==================================================================

def run_scaling_test(config):
    """Run memory scaling test at fixed atom sizes."""
    r_max = config['r_max']
    all_results = []

    print("=" * 120)
    print("TASK 1: MEMORY SCALING AT FIXED SIZES")
    print(f"Sizes: {ATOM_SIZES}")
    print(f"Backends: {BACKENDS}")
    print(f"GPU: {GPU_TOTAL_GB} GB total, {SAFETY_MARGIN_GB} GB safety margin")
    print("=" * 120)

    for pbc_label, pbc_flag in [('non-PBC', False), ('PBC', True)]:
        modes_to_test = ['energy', 'energy_forces']
        if pbc_flag:
            modes_to_test.append('energy_forces_stress')

        for n_atoms in ATOM_SIZES:
            for mode in modes_to_test:
                # Skip stress for non-PBC
                if not pbc_flag and mode == 'energy_forces_stress':
                    continue

                print(f"\n{'─'*80}")
                print(f"  [{pbc_label}] N={n_atoms:>6}  mode={mode:<25}", end='', flush=True)

                try:
                    system = generate_random_system(n_atoms, r_max=r_max, seed=SEED, pbc=pbc_flag)
                    system_data = _make_system_data(system)
                    n_edges = system['n_edges']
                except Exception as e:
                    print(f"  GEN_FAIL: {str(e)[:80]}")
                    continue

                print(f"  edges={n_edges:>7}", end='', flush=True)

                pt_result = None
                for backend in BACKENDS:
                    print(f"\n    [{backend:<20}] ", end='', flush=True)
                    result = run_worker(backend, system_data, mode)

                    status = result.get('status', 'UNKNOWN')
                    if status == 'OK':
                        alloc_gb = result.get('peak_allocated_gb', -1)
                        resv_gb = result.get('peak_reserved_gb', -1)
                        time_ms = result.get('time_ms', -1)

                        # Correctness check
                        corr, e_err, f_err, s_err = check_correctness(
                            result, pt_result, n_atoms, mode, pbc_flag)

                        e_str = f"{e_err:.2e}" if e_err is not None else '-'
                        f_str = f"{f_err:.2e}" if f_err is not None else '-'
                        s_str = f"{s_err:.2e}" if s_err is not None else '-'

                        print(f"alloc={alloc_gb:.3f}GB  resv={resv_gb:.3f}GB"
                              f"  t={time_ms:.1f}ms  E={e_str} F={f_str} S={s_str} [{corr}]")

                        row = {
                            'task': 'scaling',
                            'backend': backend,
                            'mode': mode,
                            'pbc': pbc_label,
                            'n_atoms': n_atoms,
                            'n_edges': n_edges,
                            'peak_allocated_gb': alloc_gb,
                            'peak_reserved_gb': resv_gb,
                            'time_ms': time_ms,
                            'compile_ms': result.get('compile_ms', 0),
                            'e_err': e_err if e_err is not None else '',
                            'f_err': f_err if f_err is not None else '',
                            's_err': s_err if s_err is not None else '',
                            'correctness': corr,
                            'status': 'OK' if corr == 'PASS' else ('INVALID' if corr == 'FAIL' else corr),
                        }
                        all_results.append(row)

                        if backend == 'pytorch':
                            pt_result = result
                    elif status == 'OOM':
                        print("OOM")
                        all_results.append({
                            'task': 'scaling', 'backend': backend, 'mode': mode,
                            'pbc': pbc_label, 'n_atoms': n_atoms, 'n_edges': n_edges,
                            'peak_allocated_gb': '', 'peak_reserved_gb': '',
                            'time_ms': '', 'compile_ms': '',
                            'e_err': '', 'f_err': '', 's_err': '',
                            'correctness': '', 'status': 'OOM',
                        })
                    else:
                        err = result.get('error', 'unknown')[:100]
                        print(f"ERR: {err}")
                        all_results.append({
                            'task': 'scaling', 'backend': backend, 'mode': mode,
                            'pbc': pbc_label, 'n_atoms': n_atoms, 'n_edges': n_edges,
                            'peak_allocated_gb': '', 'peak_reserved_gb': '',
                            'time_ms': '', 'compile_ms': '',
                            'e_err': '', 'f_err': '', 's_err': '',
                            'correctness': '', 'status': f'ERROR: {err}',
                        })

    return all_results


# ==================================================================
# Task 2: Maximum size binary search
# ==================================================================

def find_max_size(backend, mode, pbc_flag, r_max, lo=MAX_SEARCH_LO, hi=MAX_SEARCH_HI):
    """Binary search for maximum N_atoms that doesn't OOM.

    Returns (max_n_atoms, n_edges, peak_mem_gb, status) tuple.
    """
    best_ok = (0, 0, 0.0, 'never_ran')
    best_oom = None

    while lo <= hi:
        mid = (lo + hi) // 2
        # Avoid too small steps near boundary
        if hi - lo <= 10:
            mid = lo  # linear scan final stretch

        print(f"      binary search: trying N={mid} (range [{lo}, {hi}])", end='', flush=True)

        try:
            system = generate_random_system(mid, r_max=r_max, seed=SEED, pbc=pbc_flag)
            system_data = _make_system_data(system)
        except Exception as e:
            print(f"  gen_fail")
            hi = mid - 1
            continue

        result = run_worker(backend, system_data, mode, timeout=900)

        if result.get('status') == 'OK':
            # Also check correctness
            corr, _, _, _ = check_correctness(result, result, mid, mode, pbc_flag)
            if corr == 'PASS':
                alloc = result.get('peak_allocated_gb', 0)
                resv = result.get('peak_reserved_gb', 0)
                mem_gb = max(alloc, resv)
                print(f"  OK  mem={mem_gb:.2f}GB")
                best_ok = (mid, system['n_edges'], mem_gb, 'OK')
                lo = mid + 1
            else:
                print(f"  INVALID (correctness fail)")
                hi = mid - 1
        elif result.get('status') == 'OOM':
            print("  OOM")
            best_oom = mid
            hi = mid - 1
        else:
            err = result.get('error', '')[:60]
            print(f"  ERR: {err}")
            # Treat errors other than OOM as failure
            hi = mid - 1

    return best_ok


def run_max_size_search(config):
    """Find maximum runnable N_atoms for each backend/mode/pbc combination."""
    r_max = config['r_max']
    all_results = []

    print("\n" + "=" * 120)
    print("TASK 2: MAXIMUM RUNNABLE SYSTEM SIZE (binary search)")
    print(f"Search range: [{MAX_SEARCH_LO}, {MAX_SEARCH_HI}]")
    print(f"GPU: {GPU_TOTAL_GB} GB, safety margin: {SAFETY_MARGIN_GB} GB")
    print("=" * 120)

    search_cases = [
        ('non-PBC energy',           False, 'energy'),
        ('non-PBC energy_forces',    False, 'energy_forces'),
        ('PBC energy_forces',         True,  'energy_forces'),
        ('PBC energy_forces_stress',  True,  'energy_forces_stress'),
    ]

    for case_name, pbc_flag, mode in search_cases:
        print(f"\n{'─'*80}")
        print(f"  CASE: {case_name}")

        for backend in BACKENDS:
            print(f"\n  [{backend}]", end='', flush=True)
            max_n, max_edges, peak_mem, status = find_max_size(
                backend, mode, pbc_flag, r_max)

            print(f"  -> max_N={max_n}  edges={max_edges}  mem={peak_mem:.2f}GB  [{status}]")

            all_results.append({
                'task': 'max_size',
                'backend': backend,
                'case': case_name,
                'mode': mode,
                'pbc': 'PBC' if pbc_flag else 'non-PBC',
                'max_n_atoms': max_n,
                'n_edges_at_max': max_edges,
                'peak_mem_gb': round(peak_mem, 3) if peak_mem > 0 else '',
                'status': status,
            })

    return all_results


# ==================================================================
# Output
# ==================================================================

def print_summary(all_scaling, all_maxsize):
    """Print console summary tables."""

    print("\n\n" + "=" * 140)
    print("MEMORY SCALING SUMMARY — PEAK ALLOCATED MEMORY (GB)")
    print("=" * 140)

    # Group by mode+pbc
    groups = {}
    for r in all_scaling:
        key = (r['mode'], r['pbc'])
        groups.setdefault(key, []).append(r)

    for (mode, pbc), rows in sorted(groups.items()):
        print(f"\n--- {mode} ({pbc}) ---")
        header = (f"{'backend':<20s}"
                  + ''.join(f"{n:>9s}" for n in ATOM_SIZES))
        print(header)
        print("-" * len(header))

        for b in BACKENDS:
            line = f"{b:<20s}"
            for n in ATOM_SIZES:
                match = [r for r in rows if r['backend'] == b and r['n_atoms'] == n]
                if match and match[0]['status'] == 'OK':
                    val = match[0]['peak_allocated_gb']
                    line += f"{val:>9.3f}"
                elif match and match[0]['status'] == 'OOM':
                    line += f"{'OOM':>9s}"
                else:
                    line += f"{'—':>9s}"
            print(line)

    # Max size table
    print("\n\n" + "=" * 110)
    print("MAXIMUM RUNNABLE SYSTEM SIZE")
    print("=" * 110)
    header = (f"{'backend':<20s} "
              f"{'non-PBC E':>12s} {'non-PBC EF':>14s} "
              f"{'PBC EF':>10s} {'PBC EFS':>14s}")
    print(header)
    print("-" * len(header))

    for b in BACKENDS:
        line = f"{b:<20s}"
        for case_key in [('non-PBC energy', 'energy'), ('non-PBC energy_forces', 'energy_forces'),
                         ('PBC energy_forces', 'energy_forces'), ('PBC energy_forces_stress', 'energy_forces_stress')]:
            match = [r for r in all_maxsize if r['backend'] == b and r['case'] == case_key[0]]
            if match:
                m = match[0]
                if m['status'] == 'OK' and m['max_n_atoms'] > 0:
                    line += f"{m['max_n_atoms']:>8d}({m['peak_mem_gb']:>4.1f}G)"
                else:
                    line += f"{'FAIL':>13s}"
            else:
                line += f"{'—':>13s}"
        print(line)


def save_results(all_scaling, all_maxsize):
    """Save results to CSV files."""
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # Scaling results
    csv_path = os.path.join(out_dir, 'benchmark_memory_results.csv')
    if all_scaling:
        keys = list(all_scaling[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_scaling)
        print(f"\nScaling results saved: {csv_path}")

    # Max size results
    csv_path2 = os.path.join(out_dir, 'benchmark_max_size.csv')
    if all_maxsize:
        keys2 = list(all_maxsize[0].keys())
        with open(csv_path2, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys2, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_maxsize)
        print(f"Max-size results saved: {csv_path2}")


# ==================================================================
# Main
# ==================================================================

def main():
    config = load_checkpoint_config()
    r_max = config['r_max']

    print("=" * 120)
    print("TF-MACE MEMORY SCALING BENCHMARK")
    print(f"Checkpoint: small MACE (config from {CKPT_JSON})")
    print(f"dtype: float64 | GPU: RTX 3060 Laptop {GPU_TOTAL_GB}GB")
    print(f"Correctness: E < max(1e-6, 1e-8*N), F < 1e-5, S < 1e-4 (PBC)")
    print("=" * 120)

    # Task 1: Fixed-size scaling
    all_scaling = run_scaling_test(config)

    # Task 2: Max size search
    all_maxsize = run_max_size_search(config)

    # Summary & output
    print_summary(all_scaling, all_maxsize)
    save_results(all_scaling, all_maxsize)

    print("\n" + "=" * 120)
    print("BENCHMARK COMPLETE")
    print("=" * 120)


if __name__ == '__main__':
    main()
