#!/usr/bin/env python3
"""
Shell-sparse MACE Ablation Benchmark
======================================

Tests whether distance-based edge splitting reduces TF-XLA memory.

Key question: Can we run FCC 6912 atoms energy_forces by dropping
far-edge messages?

Usage:
    python3 tf_mace/benchmark_shell_sparse.py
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

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON

FCC_A = 3.59
BCC_A = 2.87
SEED = 42

# Test configurations
SUPERCELLS = [
    ('FCC', 10, 10, 10, FCC_A),   # 4000 atoms
    ('FCC', 12, 12, 12, FCC_A),   # 6912 atoms
    ('BCC', 12, 12, 12, BCC_A),   # 3456 atoms
]

R_SPLITS = [3.0, 3.5, 4.0, 4.5]
METHODS = ['far_zero']  # far_scalar_only/far_low_order don't reduce memory
MODES = ['energy', 'energy_forces']

WORKER_SCRIPT = os.path.join(_this_dir, '_shell_sparse_worker.py')


def build_supercell(lattice, nx, ny, nz, a, seed=42):
    rng = np.random.RandomState(seed)
    if lattice == 'FCC':
        basis = np.array([
            [0.0, 0.0, 0.0], [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5], [0.0, 0.5, 0.5],
        ], dtype=np.float64)
    else:  # BCC
        basis = np.array([
            [0.0, 0.0, 0.0], [0.5, 0.5, 0.5],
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
        'cell': cell, 'n_atoms': n_atoms, 'lattice': lattice,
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


def run_worker(method, r_split, system_data, mode, timeout=600):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, WORKER_SCRIPT, method, str(r_split), tmp_path, mode],
            capture_output=True, text=True, timeout=timeout, cwd=_project_root,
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

    print("=" * 110)
    print("SHELL-SPARSE MACE ABLATION")
    print(f"Checkpoint: small MACE | cutoff={r_max} Å")
    print(f"Target: FCC 6912 atoms energy_forces without OOM")
    print(f"Methods: {METHODS}")
    print(f"r_splits: {R_SPLITS}")
    print("=" * 110)

    # Build structures
    structures = []
    for lattice, nx, ny, nz, a in SUPERCELLS:
        struct = build_supercell(lattice, nx, ny, nz, a, seed=SEED)
        system = build_nl_and_system(struct, r_max)
        structures.append(system)

    print(f"\n{'─'*110}")
    print("STRUCTURE SUMMARY")
    for s in structures:
        print(f"  {s['lattice']} {s['supercell']}: {s['n_atoms']} atoms, "
              f"{s['n_edges']} edges, avg_nbrs={s['avg_neighbors']:.1f}")

    all_results = []
    full_ref = {}  # per (supercell, mode) -> reference result

    for system in structures:
        n_atoms = system['n_atoms']
        n_edges = system['n_edges']
        supercell = system['supercell']
        lattice = system['lattice']
        system_data = _make_system_data(system)

        for mode in MODES:
            print(f"\n{'─'*110}")
            print(f"  {lattice} {supercell}: N={n_atoms}  edges={n_edges}  mode={mode}")

            # Full reference first
            label = "full reference"
            print(f"    [{label:<30}] ", end='', flush=True)
            result = run_worker('full', r_max, system_data, mode)
            status = result.get('status', 'UNKNOWN')

            if status == 'OK':
                alloc_gb = result.get('peak_allocated_gb', -1)
                time_ms = result.get('time_ms', -1)
                print(f"alloc={alloc_gb:.3f}GB  t={time_ms:.1f}ms")
                full_ref[(supercell, mode)] = result
                all_results.append({
                    'method': 'full', 'r_split': r_max,
                    'lattice': lattice, 'supercell': supercell,
                    'n_atoms': n_atoms, 'n_edges_total': n_edges,
                    'n_edges_full': n_edges, 'n_edges_sparse': 0,
                    'mode': mode,
                    'peak_allocated_gb': alloc_gb,
                    'peak_reserved_gb': result.get('peak_reserved_gb', ''),
                    'time_ms': round(time_ms, 1),
                    'e_err': 0, 'f_err': 0,
                    'status': 'OK',
                })
            else:
                print(f"{status}")
                all_results.append({
                    'method': 'full', 'r_split': r_max,
                    'lattice': lattice, 'supercell': supercell,
                    'n_atoms': n_atoms, 'n_edges_total': n_edges,
                    'n_edges_full': n_edges, 'n_edges_sparse': 0,
                    'mode': mode,
                    'peak_allocated_gb': '', 'peak_reserved_gb': '',
                    'time_ms': '', 'e_err': '', 'f_err': '',
                    'status': status,
                })

            # Shell-sparse ablations
            for r_split in R_SPLITS:
                for method in METHODS:
                    label = f"{method} r_split={r_split}"
                    print(f"    [{label:<30}] ", end='', flush=True)

                    result = run_worker(method, r_split, system_data, mode)
                    status = result.get('status', 'UNKNOWN')

                    if status == 'OK':
                        alloc_gb = result.get('peak_allocated_gb', -1)
                        time_ms = result.get('time_ms', -1)
                        n_near = result.get('n_near', n_edges)
                        n_far = result.get('n_far', 0)

                        # Correctness vs full reference
                        e_err = None
                        f_err = None
                        ref = full_ref.get((supercell, mode))
                        if ref and ref.get('status') == 'OK':
                            e_err = float(np.max(np.abs(
                                np.array(result.get('energy', [])) -
                                np.array(ref.get('energy', [])))))
                            if mode == 'energy_forces' and result.get('forces') and ref.get('forces'):
                                f_err = float(np.max(np.abs(
                                    np.array(result['forces']) -
                                    np.array(ref['forces']))))

                        e_str = f"{e_err:.4e}" if e_err is not None else '-'
                        f_str = f"{f_err:.4e}" if f_err is not None else '-'

                        print(f"alloc={alloc_gb:.3f}GB  t={time_ms:.1f}ms"
                              f"  near={n_near} far={n_far}"
                              f"  E={e_str} F={f_str}")

                        all_results.append({
                            'method': method, 'r_split': r_split,
                            'lattice': lattice, 'supercell': supercell,
                            'n_atoms': n_atoms, 'n_edges_total': n_edges,
                            'n_edges_full': n_near, 'n_edges_sparse': n_far,
                            'mode': mode,
                            'peak_allocated_gb': alloc_gb,
                            'peak_reserved_gb': result.get('peak_reserved_gb', ''),
                            'time_ms': round(time_ms, 1),
                            'e_err': e_err if e_err is not None else '',
                            'f_err': f_err if f_err is not None else '',
                            'status': 'OK',
                        })
                    elif status == 'OOM':
                        n_near = result.get('n_near', '?')
                        n_far = result.get('n_far', '?')
                        print(f"OOM  near={n_near} far={n_far}")
                        all_results.append({
                            'method': method, 'r_split': r_split,
                            'lattice': lattice, 'supercell': supercell,
                            'n_atoms': n_atoms, 'n_edges_total': n_edges,
                            'n_edges_full': result.get('n_near', ''),
                            'n_edges_sparse': result.get('n_far', ''),
                            'mode': mode,
                            'peak_allocated_gb': '', 'peak_reserved_gb': '',
                            'time_ms': '', 'e_err': '', 'f_err': '',
                            'status': 'OOM',
                        })
                    else:
                        err = result.get('error', 'unknown')[:100]
                        print(f"ERR: {err}")
                        all_results.append({
                            'method': method, 'r_split': r_split,
                            'lattice': lattice, 'supercell': supercell,
                            'n_atoms': n_atoms, 'n_edges_total': n_edges,
                            'n_edges_full': '', 'n_edges_sparse': '',
                            'mode': mode,
                            'peak_allocated_gb': '', 'peak_reserved_gb': '',
                            'time_ms': '', 'e_err': '', 'f_err': '',
                            'status': f'ERROR: {err}',
                        })

    # Summary
    print(f"\n\n{'='*110}")
    print("SHELL-SPARSE ABLATION RESULTS")
    print(f"{'='*110}")

    for mode in MODES:
        print(f"\n--- {mode} ---")
        header = (f"{'method':<12} {'r_split':>7} {'lattice':<5} {'supercell':<10} "
                  f"{'N_atoms':>8} {'N_full':>8} {'N_sparse':>8} "
                  f"{'alloc_GB':>10} {'time_ms':>10} {'E_err':>12} {'F_err':>12} {'status':>8}")
        print(header)
        print("-" * len(header))
        for r in all_results:
            if r['mode'] != mode:
                continue
            if r['status'] == 'OK':
                print(f"{r['method']:<12} {r['r_split']:>7.1f} {r['lattice']:<5} {r['supercell']:<10} "
                      f"{r['n_atoms']:>8} {r['n_edges_full']:>8} {r['n_edges_sparse']:>8} "
                      f"{r['peak_allocated_gb']:>10.3f} {r['time_ms']:>10.1f} "
                      f"{r.get('e_err',''):>12} {r.get('f_err',''):>12} {'OK':>8}")
            else:
                print(f"{r['method']:<12} {r['r_split']:>7.1f} {r['lattice']:<5} {r['supercell']:<10} "
                      f"{r['n_atoms']:>8} {str(r.get('n_edges_full','')):>8} {str(r.get('n_edges_sparse','')):>8} "
                      f"{'':>10} {'':>10} {'':>12} {'':>12} {r['status'][:8]:>8}")

    # Key comparison: memory reduction
    print(f"\n\n{'='*110}")
    print("KEY COMPARISON: Memory reduction by edge filtering")
    print(f"{'='*110}")
    for mode in MODES:
        print(f"\n--- {mode} (peak allocated GB) ---")
        for lattice, nx, ny, nz, a in SUPERCELLS:
            sc = f'{nx}x{ny}x{nz}'
            print(f"\n  {lattice} {sc}:")
            full = [r for r in all_results
                    if r['method'] == 'full' and r['supercell'] == sc
                    and r['mode'] == mode and r['status'] == 'OK']
            if full:
                print(f"    Full (r_cut={r_max}):  {full[0]['peak_allocated_gb']:.3f} GB")
            for r_split in R_SPLITS:
                sparse = [r for r in all_results
                          if r['method'] == 'far_zero' and r['r_split'] == r_split
                          and r['supercell'] == sc and r['mode'] == mode
                          and r['status'] == 'OK']
                if sparse:
                    mem = sparse[0]['peak_allocated_gb']
                    n_full = sparse[0]['n_edges_full']
                    n_total = sparse[0]['n_edges_total']
                    pct = n_full / n_total * 100 if n_total > 0 else 0
                    if full:
                        mem_pct = mem / full[0]['peak_allocated_gb'] * 100
                        print(f"    far_zero r={r_split}: {mem:.3f} GB ({mem_pct:.0f}% of full)  "
                              f"edges={n_full}/{n_total} ({pct:.0f}%)")
                    else:
                        print(f"    far_zero r={r_split}: {mem:.3f} GB  edges={n_full}/{n_total} ({pct:.0f}%)")
                else:
                    oom = [r for r in all_results
                           if r['method'] == 'far_zero' and r['r_split'] == r_split
                           and r['supercell'] == sc and r['mode'] == mode]
                    if oom:
                        print(f"    far_zero r={r_split}: OOM")

    # Verdict
    print(f"\n\n{'='*110}")
    target_6912 = [r for r in all_results
                   if r['n_atoms'] == 6912 and r['mode'] == 'energy_forces'
                   and r['method'] == 'far_zero' and r['status'] == 'OK']
    if target_6912:
        for r in target_6912:
            mem = r['peak_allocated_gb']
            f_err = r.get('f_err', '')
            print(f"far_zero r={r['r_split']}: 6912 atoms EF PASS — {mem:.3f} GB, F_err={f_err}")
    else:
        print("far_zero: 6912 atoms energy_forces — ALL OOM")
    print(f"{'='*110}")

    # Save CSV
    csv_path = os.path.join(_this_dir, 'benchmark_shell_sparse_results.csv')
    if all_results:
        keys = list(all_results[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nResults saved: {csv_path}")


if __name__ == '__main__':
    main()
