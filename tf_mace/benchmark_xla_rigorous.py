#!/usr/bin/env python3
"""
TF-MACE Rigorous XLA Benchmark
================================

Fair comparison of PyTorch / TF eager / tf.function / XLA / SavedModel.

Key fairness guarantees:
- PyTorch: torch.cuda.synchronize() before and after each timing
- TF: .numpy() on output to force GPU sync
- XLA: compile time recorded separately, not included in timing
- All backends: same edge_index, shifts, cell, checkpoint, dtype=float64
- warmup=5, timing_runs=30, report mean/std/median
- Correctness: compare against PyTorch reference energy/forces/stress

Usage:
    python tf_mace/benchmark_xla_rigorous.py
"""
import csv
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

from benchmark import load_checkpoint_config, generate_random_system, CKPT_NPZ, CKPT_JSON, REF_DIR

WARMUP = 5
TIMING_RUNS = 30
SEED = 42

WORKER_SCRIPT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '_xla_worker.py')

BACKENDS = ['pytorch', 'tensorflow_eager', 'tensorflow_tffunction', 'tensorflow_xla', 'savedmodel']


def run_worker(backend, system_data, mode, warmup, timing_runs):
    """Run the worker subprocess, passing system_data via a temp JSON file.

    Returns the parsed JSON result dict, or None on failure.
    """
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name

    try:
        proc = subprocess.run(
            [
                sys.executable, WORKER_SCRIPT,
                backend, tmp_path, mode,
                str(warmup), str(timing_runs),
            ],
            capture_output=True, text=True, timeout=600,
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


def main():
    config = load_checkpoint_config()
    r_max = config['r_max']

    # Define test cases
    cases = [
        ('non-PBC 100 atoms', 100, False),
        ('non-PBC 500 atoms', 500, False),
        ('non-PBC 1000 atoms', 1000, False),
        ('PBC 100 atoms', 100, True),
        ('PBC 500 atoms', 500, True),
    ]

    modes = ['energy', 'energy_forces', 'energy_forces_stress']

    print("=" * 100)
    print("TF-MACE Rigorous XLA Benchmark")
    print(f"Warmup={WARMUP}, Timing runs={TIMING_RUNS}, dtype=float64")
    print("=" * 100)

    all_results = []

    for case_name, n_atoms, pbc in cases:
        for mode in modes:
            # Skip stress for non-PBC
            if not pbc and mode == 'energy_forces_stress':
                continue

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

            print(f"\n{'='*80}")
            print(f"  {case_name} / {mode}  (N={n_atoms}, edges={n_edges})")
            print(f"{'='*80}")

            # Get PyTorch reference first
            pt_result = None
            for backend in BACKENDS:
                print(f"  [{backend}] ", end='', flush=True)
                result = run_worker(backend, system_data, mode, WARMUP, TIMING_RUNS)

                if result.get('status') == 'OK':
                    time_ms = result['time_ms']
                    std_ms = result.get('time_std_ms', 0)
                    median_ms = result.get('time_median_ms', time_ms)
                    compile_ms = result.get('compile_ms', 0)
                    peak_gb = result.get('peak_mem_GB', -1)

                    # Correctness check against PyTorch
                    e_err = 'N/A'
                    f_err = 'N/A'
                    s_err = 'N/A'
                    correctness = 'N/A'

                    if pt_result is not None and backend != 'pytorch':
                        pt_energy = np.array(pt_result.get('energy', []))
                        tf_energy = np.array(result.get('energy', []))
                        if len(pt_energy) > 0 and len(tf_energy) > 0:
                            e_err_val = float(np.max(np.abs(pt_energy - tf_energy)))
                            e_err = f"{e_err_val:.2e}"
                            e_pass = e_err_val < max(1e-6, 1e-8 * n_atoms)

                            if 'forces' in result and 'forces' in pt_result:
                                pt_forces = np.array(pt_result['forces'])
                                tf_forces = np.array(result['forces'])
                                f_err_val = float(np.max(np.abs(pt_forces - tf_forces)))
                                f_err = f"{f_err_val:.2e}"
                                f_pass = f_err_val < 1e-5
                            else:
                                f_pass = True

                            if 'stress' in result and 'stress' in pt_result:
                                pt_stress = np.array(pt_result['stress'])
                                tf_stress = np.array(result['stress'])
                                s_err_val = float(np.max(np.abs(pt_stress - tf_stress)))
                                s_err = f"{s_err_val:.2e}"
                                s_pass = s_err_val < 1e-4
                            else:
                                s_pass = True

                            correctness = 'PASS' if (e_pass and f_pass and s_pass) else 'FAIL'

                    print(f"{time_ms:.1f} +/- {std_ms:.1f} ms (median {median_ms:.1f})"
                          f"  compile={compile_ms:.0f}ms  mem={peak_gb:.3f}GB"
                          f"  E_err={e_err}  F_err={f_err}  S_err={s_err}  [{correctness}]")

                    result['case'] = case_name
                    result['mode'] = mode
                    result['n_edges'] = n_edges
                    result['pbc'] = pbc
                    result['e_err'] = e_err
                    result['f_err'] = f_err
                    result['s_err'] = s_err
                    result['correctness'] = correctness
                    all_results.append(result)

                    if backend == 'pytorch':
                        pt_result = result
                else:
                    error = result.get('error', 'unknown')
                    if 'OOM' in error or 'RESOURCE_EXHAUSTED' in error:
                        print("OOM")
                    else:
                        print(f"ERROR: {error[:100]}")
                    all_results.append({
                        'backend': backend, 'case': case_name, 'mode': mode,
                        'n_atoms': n_atoms, 'n_edges': n_edges, 'pbc': pbc,
                        'status': result.get('status', 'ERROR'),
                        'error': error[:200],
                    })

    # ============================================================
    # Summary table
    # ============================================================
    print(f"\n{'='*120}")
    print("RIGOROUS BENCHMARK SUMMARY")
    print(f"{'='*120}")

    header = (f"{'backend':<20s} {'system':<20s} {'mode':<20s} "
              f"{'mean_ms':>8s} {'std_ms':>7s} {'median_ms':>9s} "
              f"{'compile_ms':>10s} {'mem_GB':>7s} "
              f"{'E_err':>10s} {'F_err':>10s} {'S_err':>10s} {'status':>6s}")
    print(header)
    print("-" * len(header))

    for r in all_results:
        if r.get('status') == 'OK':
            print(f"{r['backend']:<20s} {r['case']:<20s} {r['mode']:<20s} "
                  f"{r['time_ms']:>8.1f} {r.get('time_std_ms',0):>7.1f} {r.get('time_median_ms',0):>9.1f} "
                  f"{r.get('compile_ms',0):>10.0f} {r.get('peak_mem_GB',-1):>7.3f} "
                  f"{r.get('e_err','N/A'):>10s} {r.get('f_err','N/A'):>10s} {r.get('s_err','N/A'):>10s} "
                  f"{r.get('correctness','N/A'):>6s}")
        else:
            print(f"{r['backend']:<20s} {r['case']:<20s} {r['mode']:<20s} "
                  f"{'ERROR':>8s} {'':>7s} {'':>9s} {'':>10s} {'':>7s} "
                  f"{'':>10s} {'':>10s} {'':>10s} {r.get('status',''):>6s}")

    # Save CSV
    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'benchmark_xla_results.csv')
    with open(csv_path, 'w', newline='') as f:
        keys = ['backend', 'case', 'mode', 'n_atoms', 'n_edges', 'pbc',
                'time_ms', 'time_std_ms', 'time_median_ms', 'compile_ms',
                'peak_mem_GB', 'e_err', 'f_err', 's_err', 'correctness', 'status']
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
        writer.writeheader()
        for r in all_results:
            writer.writerow({k: r.get(k, '') for k in keys})
    print(f"\nResults saved to: {csv_path}")


if __name__ == '__main__':
    main()
