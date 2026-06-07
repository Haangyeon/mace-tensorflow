#!/usr/bin/env python3
"""
Force Memory Optimization Benchmark
=====================================

Target: Make TF-XLA energy_forces run at FCC 6912 atoms without OOM.

Tests:
  1. Baseline (recompute=False) vs recompute=True
  2. PyTorch reference
  3. FCC HEA 4000 and 6912 atoms

Usage:
    python3 tf_mace/benchmark_force_memory.py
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

_this_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.join(_this_dir, '..')
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON, e_threshold

TOL_F = 1e-5

FCC_A = 3.59
SUPERCELL_SIZES = [8, 10, 12]  # 2048, 4000, 6912 atoms
SEED = 42

# Test configurations: (backend, recompute, dtype, force_chunk_size)
# force_chunk_size=0 means no chunking (XLA), >0 means chunking (eager)
CONFIGS = [
    ('pytorch', False, 'float64', 0),
    ('tensorflow_xla', False, 'float64', 0),       # XLA baseline
    ('tensorflow_xla', True, 'float64', 0),         # XLA + recompute
    ('tensorflow_xla', False, 'float64', 1000),     # eager + chunk 1000
    ('tensorflow_xla', False, 'float64', 500),      # eager + chunk 500
    ('tensorflow_xla', False, 'float64', 200),      # eager + chunk 200
]

WORKER_SCRIPT = os.path.join(_this_dir, '_force_worker.py')


def build_fcc_supercell(nx, ny, nz, a=FCC_A, seed=42):
    rng = np.random.RandomState(seed)
    basis = np.array([
        [0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
        [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
    ], dtype=np.float64)
    positions = []
    for ix in range(nx):
        for iy in range(ny):
            for iz in range(nz):
                offset = np.array([ix, iy, iz], dtype=np.float64)
                for b in basis:
                    positions.append((offset + b) * a)
    positions = np.array(positions, dtype=np.float64)
    n_atoms = len(positions)
    atomic_numbers = rng.choice([1, 6, 7, 8], size=n_atoms)
    cell = np.eye(3, dtype=np.float64) * np.array([nx * a, ny * a, nz * a])
    return {
        'positions': positions, 'atomic_numbers': atomic_numbers,
        'cell': cell, 'n_atoms': n_atoms, 'lattice': 'FCC',
        'supercell': f'{nx}x{ny}x{nz}',
    }


def build_nl_and_system(struct, r_max):
    from benchmark import _build_nl
    positions = struct['positions']
    cell = struct['cell']
    atomic_numbers = struct['atomic_numbers']
    n_atoms = struct['n_atoms']
    edge_index, unit_shifts = _build_nl(positions, r_max, cell, pbc=True)
    shifts = unit_shifts @ cell
    n_edges = edge_index.shape[1]
    elem_map = {1: 0, 6: 1, 7: 2, 8: 3}
    node_attrs = np.zeros((n_atoms, 4), dtype=np.float64)
    for i, z in enumerate(atomic_numbers):
        node_attrs[i, elem_map[z]] = 1.0
    return {
        'positions': positions, 'edge_index': edge_index,
        'node_attrs': node_attrs, 'batch': np.zeros(n_atoms, dtype=np.int32),
        'shifts': shifts, 'unit_shifts': unit_shifts, 'cell': cell,
        'n_atoms': n_atoms, 'n_edges': n_edges, 'pbc': True,
        'lattice': struct['lattice'], 'supercell': struct['supercell'],
        'avg_neighbors': n_edges / n_atoms,
    }


def _make_system_data(system):
    return {
        'positions': system['positions'].tolist(),
        'edge_index': system['edge_index'].tolist(),
        'node_attrs': system['node_attrs'].tolist(),
        'batch': system['batch'].tolist(),
        'shifts': system['shifts'].tolist(),
        'unit_shifts': system['unit_shifts'].tolist(),
        'cell': system['cell'].tolist(),
        'n_atoms': system['n_atoms'], 'n_edges': system['n_edges'],
        'pbc': system['pbc'],
    }


def run_worker(backend, recompute, dtype, force_chunk_size, system_data, mode, timeout=600):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name
    try:
        cmd = [sys.executable, WORKER_SCRIPT, backend, str(recompute), dtype, tmp_path, mode]
        if force_chunk_size > 0:
            cmd.append(f'--force-chunk-size={force_chunk_size}')
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=_project_root,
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

    print("=" * 100)
    print("FORCE MEMORY OPTIMIZATION BENCHMARK")
    print(f"Checkpoint: small MACE | cutoff={r_max} Å | FCC a={FCC_A} Å")
    print(f"Target: TF-XLA energy_forces at 6912 atoms without OOM")
    print(f"Configs: {CONFIGS}")
    print("=" * 100)

    structures = []
    for sz in SUPERCELL_SIZES:
        struct = build_fcc_supercell(sz, sz, sz, seed=SEED)
        system = build_nl_and_system(struct, r_max)
        structures.append(system)

    print(f"\n{'─'*100}")
    print("STRUCTURE SUMMARY")
    for s in structures:
        print(f"  {s['lattice']} {s['supercell']}: {s['n_atoms']} atoms, "
              f"{s['n_edges']} edges, avg_nbrs={s['avg_neighbors']:.1f}")

    all_results = []
    pt_ref = None

    for system in structures:
        n_atoms = system['n_atoms']
        n_edges = system['n_edges']
        supercell = system['supercell']
        system_data = _make_system_data(system)

        print(f"\n{'─'*100}")
        print(f"  FCC {supercell}: N={n_atoms}  edges={n_edges}  mode=energy_forces")

        for backend, recompute, dtype_str, chunk_size in CONFIGS:
            chunk_label = f"chunk={chunk_size}" if chunk_size > 0 else "XLA"
            label = f"{backend} {chunk_label} recompute={recompute} {dtype_str}"
            print(f"    [{label:<50}] ", end='', flush=True)

            result = run_worker(backend, recompute, dtype_str, chunk_size, system_data, 'energy_forces')
            status = result.get('status', 'UNKNOWN')

            if status == 'OK':
                alloc_gb = result.get('peak_allocated_gb', -1)
                resv_gb = result.get('peak_reserved_gb', -1)
                time_ms = result.get('time_ms', -1)
                compile_ms = result.get('compile_ms', 0)

                # Correctness check
                f_err = None
                if backend == 'pytorch' and not recompute:
                    pt_ref = result

                if pt_ref and backend != 'pytorch':
                    f_err = float(np.max(np.abs(
                        np.array(result.get('forces', [])) - np.array(pt_ref.get('forces', [])))))
                    f_pass = f_err < TOL_F
                elif backend == 'pytorch':
                    f_err = 0.0
                    f_pass = True
                else:
                    f_pass = True

                e_err_val = None
                if pt_ref:
                    e_err_val = float(np.max(np.abs(
                        np.array(result.get('energy', [])) - np.array(pt_ref.get('energy', [])))))

                e_str = f"{e_err_val:.2e}" if e_err_val is not None else '-'
                f_str = f"{f_err:.2e}" if f_err is not None else '-'
                corr = 'PASS' if f_pass else 'FAIL'

                print(f"alloc={alloc_gb:.3f}GB  resv={resv_gb:.3f}GB"
                      f"  t={time_ms:.1f}ms  compile={compile_ms:.0f}ms"
                      f"  E={e_str} F={f_str} [{corr}]")

                row = {
                    'backend': backend, 'recompute': recompute, 'dtype': dtype_str,
                    'force_chunk_size': chunk_size,
                    'supercell': supercell, 'n_atoms': n_atoms, 'n_edges': n_edges,
                    'avg_neighbors': round(system['avg_neighbors'], 2),
                    'mode': 'energy_forces',
                    'peak_allocated_gb': alloc_gb, 'peak_reserved_gb': resv_gb,
                    'time_ms': round(time_ms, 1), 'compile_ms': compile_ms,
                    'e_err': e_err_val if e_err_val is not None else '',
                    'f_err': f_err if f_err is not None else '',
                    'correctness': corr, 'status': 'OK' if f_pass else 'INVALID',
                }
                all_results.append(row)
            elif status == 'OOM':
                print("OOM")
                all_results.append({
                    'backend': backend, 'recompute': recompute, 'dtype': dtype_str,
                    'force_chunk_size': chunk_size,
                    'supercell': supercell, 'n_atoms': n_atoms, 'n_edges': n_edges,
                    'avg_neighbors': round(system['avg_neighbors'], 2),
                    'mode': 'energy_forces',
                    'peak_allocated_gb': '', 'peak_reserved_gb': '',
                    'time_ms': '', 'compile_ms': '',
                    'e_err': '', 'f_err': '', 'correctness': '', 'status': 'OOM',
                })
            else:
                err = result.get('error', 'unknown')[:120]
                print(f"ERR: {err}")
                all_results.append({
                    'backend': backend, 'recompute': recompute, 'dtype': dtype_str,
                    'force_chunk_size': chunk_size,
                    'supercell': supercell, 'n_atoms': n_atoms, 'n_edges': n_edges,
                    'avg_neighbors': round(system['avg_neighbors'], 2),
                    'mode': 'energy_forces',
                    'peak_allocated_gb': '', 'peak_reserved_gb': '',
                    'time_ms': '', 'compile_ms': '',
                    'e_err': '', 'f_err': '', 'correctness': '',
                    'status': f'ERROR: {err}',
                })

    # Summary
    print(f"\n\n{'='*100}")
    print("FORCE MEMORY OPTIMIZATION RESULTS")
    print(f"{'='*100}")
    header = (f"{'backend':<20} {'recompute':<10} {'supercell':<10} "
              f"{'N_atoms':>8} {'alloc_GB':>10} {'resv_GB':>10} {'time_ms':>10} "
              f"{'F_err':>12} {'status':>8}")
    print(header)
    print("-" * len(header))
    for r in all_results:
        if r['status'] == 'OK' or r['status'] == 'INVALID':
            print(f"{r['backend']:<20} {str(r['recompute']):<10} {r['supercell']:<10} "
                  f"{r['n_atoms']:>8} {r['peak_allocated_gb']:>10.3f} "
                  f"{r['peak_reserved_gb']:>10.3f} {r['time_ms']:>10.1f} "
                  f"{r.get('f_err',''):>12} {r['status']:>8}")
        else:
            print(f"{r['backend']:<20} {str(r['recompute']):<10} {r['supercell']:<10} "
                  f"{r['n_atoms']:>8} {'':>10} {'':>10} {'':>10} {'':>12} {r['status'][:8]:>8}")

    # Key comparison
    print(f"\n\n{'='*100}")
    print("KEY COMPARISON: recompute=False vs True (TF-XLA float64)")
    print(f"{'='*100}")
    for sz in SUPERCELL_SIZES:
        sc = f'{sz}x{sz}x{sz}'
        no_rec = [r for r in all_results if r['backend'] == 'tensorflow_xla'
                  and not r['recompute'] and r['supercell'] == sc and r['status'] != 'OOM']
        with_rec = [r for r in all_results if r['backend'] == 'tensorflow_xla'
                    and r['recompute'] and r['supercell'] == sc and r['status'] != 'OOM']
        pt = [r for r in all_results if r['backend'] == 'pytorch'
              and r['supercell'] == sc and r['status'] != 'OOM']

        print(f"\n  FCC {sc}:")
        if pt:
            print(f"    PyTorch:         alloc={pt[0]['peak_allocated_gb']:.3f} GB  "
                  f"time={pt[0]['time_ms']:.1f} ms")
        if no_rec:
            print(f"    XLA no-recompute: alloc={no_rec[0]['peak_allocated_gb']:.3f} GB  "
                  f"time={no_rec[0]['time_ms']:.1f} ms")
        else:
            print(f"    XLA no-recompute: OOM")
        if with_rec:
            print(f"    XLA recompute:    alloc={with_rec[0]['peak_allocated_gb']:.3f} GB  "
                  f"time={with_rec[0]['time_ms']:.1f} ms")
            if no_rec:
                mem_save = (1 - with_rec[0]['peak_allocated_gb'] / no_rec[0]['peak_allocated_gb']) * 100
                time_cost = (with_rec[0]['time_ms'] / no_rec[0]['time_ms'] - 1) * 100
                print(f"    Memory saved: {mem_save:.1f}%  Time cost: +{time_cost:.1f}%")
        else:
            print(f"    XLA recompute:    OOM or ERROR")

    # Save CSV
    csv_path = os.path.join(_this_dir, 'benchmark_force_memory_results.csv')
    if all_results:
        keys = list(all_results[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nResults saved: {csv_path}")

    # Verdict
    print(f"\n{'='*100}")
    target_6912 = [r for r in all_results
                   if r['n_atoms'] == 6912 and r['backend'] == 'tensorflow_xla'
                   and r['recompute'] and r['status'] == 'OK']
    if target_6912:
        mem = target_6912[0]['peak_allocated_gb']
        f_err = target_6912[0].get('f_err', '')
        print(f"VERDICT: TF-XLA recompute 6912 atoms PASS — {mem:.3f} GB, F_err={f_err}")
        if mem <= 5.5:
            print(f"  Memory target (≤5.5 GB): PASS")
        else:
            print(f"  Memory target (≤5.5 GB): FAIL ({mem:.3f} GB)")
    else:
        print("VERDICT: TF-XLA recompute 6912 atoms — FAILED (OOM or ERROR)")
    print(f"{'='*100}")


if __name__ == '__main__':
    main()
