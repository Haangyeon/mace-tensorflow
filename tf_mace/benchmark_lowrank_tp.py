#!/usr/bin/env python3
"""
Low-rank TP Memory Benchmark
==============================

Tests whether low-rank TP weights reduce GPU memory enough to run
FCC 6912 atoms energy_forces without OOM.

Ranks tested: 4, 8, 16, 32, full
Backends: TF XLA (inference mode)
Systems: FCC HEA 4000 and 6912 atoms

Usage:
    python3 tf_mace/benchmark_lowrank_tp.py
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

TOL_F = 1e-3  # Relaxed for low-rank (initial target)

FCC_A = 3.59
SUPERCELL_SIZES = [8, 10, 12]  # 2048, 4000, 6912 atoms
RANKS = [4, 8, 16, 32, None]  # None = full rank
SEED = 42

WORKER_SCRIPT = os.path.join(_this_dir, '_lowrank_worker.py')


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


def run_worker(rank_str, system_data, mode, timeout=600):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, WORKER_SCRIPT, rank_str, tmp_path, mode],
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

    print("=" * 100)
    print("LOW-RANK TP MEMORY BENCHMARK")
    print(f"Checkpoint: small MACE | cutoff={r_max} Å | FCC a={FCC_A} Å")
    print(f"Target: FCC 6912 atoms energy_forces without OOM")
    print(f"Ranks: {RANKS}")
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
    pt_ref = {}  # per supercell

    for system in structures:
        n_atoms = system['n_atoms']
        n_edges = system['n_edges']
        supercell = system['supercell']
        system_data = _make_system_data(system)

        for mode in ['energy', 'energy_forces']:
            print(f"\n{'─'*100}")
            print(f"  FCC {supercell}: N={n_atoms}  edges={n_edges}  mode={mode}")

            for rank in RANKS:
                rank_str = str(rank) if rank is not None else 'full'
                label = f"XLA rank={rank_str}"
                print(f"    [{label:<25}] ", end='', flush=True)

                result = run_worker(rank_str, system_data, mode)
                status = result.get('status', 'UNKNOWN')

                if status == 'OK':
                    alloc_gb = result.get('peak_allocated_gb', -1)
                    resv_gb = result.get('peak_reserved_gb', -1)
                    time_ms = result.get('time_ms', -1)
                    compile_ms = result.get('compile_ms', 0)

                    e_err = result.get('e_err', None)
                    f_err = result.get('f_err', None)

                    e_str = f"{e_err:.2e}" if e_err is not None else '-'
                    f_str = f"{f_err:.2e}" if f_err is not None else '-'

                    # Store PyTorch reference for correctness
                    if rank is None and mode == 'energy_forces':
                        pt_ref[supercell] = result

                    print(f"alloc={alloc_gb:.3f}GB  t={time_ms:.1f}ms"
                          f"  E={e_str} F={f_str}")

                    row = {
                        'rank': rank_str, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(system['avg_neighbors'], 2),
                        'mode': mode,
                        'peak_allocated_gb': alloc_gb, 'peak_reserved_gb': resv_gb,
                        'time_ms': round(time_ms, 1), 'compile_ms': compile_ms,
                        'e_err': e_err if e_err is not None else '',
                        'f_err': f_err if f_err is not None else '',
                        'status': 'OK',
                    }
                    all_results.append(row)
                elif status == 'OOM':
                    print("OOM")
                    all_results.append({
                        'rank': rank_str, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(system['avg_neighbors'], 2),
                        'mode': mode,
                        'peak_allocated_gb': '', 'peak_reserved_gb': '',
                        'time_ms': '', 'compile_ms': '',
                        'e_err': '', 'f_err': '', 'status': 'OOM',
                    })
                else:
                    err = result.get('error', 'unknown')[:120]
                    print(f"ERR: {err}")
                    all_results.append({
                        'rank': rank_str, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(system['avg_neighbors'], 2),
                        'mode': mode,
                        'peak_allocated_gb': '', 'peak_reserved_gb': '',
                        'time_ms': '', 'compile_ms': '',
                        'e_err': '', 'f_err': '', 'status': f'ERROR: {err}',
                    })

    # Summary
    print(f"\n\n{'='*100}")
    print("LOW-RANK TP MEMORY RESULTS")
    print(f"{'='*100}")

    for mode in ['energy', 'energy_forces']:
        print(f"\n--- {mode} ---")
        header = (f"{'rank':<8} {'supercell':<10} {'N_atoms':>8} "
                  f"{'alloc_GB':>10} {'time_ms':>10} {'E_err':>12} {'F_err':>12} {'status':>8}")
        print(header)
        print("-" * len(header))
        for r in all_results:
            if r['mode'] != mode:
                continue
            if r['status'] == 'OK':
                print(f"{r['rank']:<8} {r['supercell']:<10} {r['n_atoms']:>8} "
                      f"{r['peak_allocated_gb']:>10.3f} {r['time_ms']:>10.1f} "
                      f"{r.get('e_err',''):>12} {r.get('f_err',''):>12} {'OK':>8}")
            else:
                print(f"{r['rank']:<8} {r['supercell']:<10} {r['n_atoms']:>8} "
                      f"{'':>10} {'':>10} {'':>12} {'':>12} {r['status'][:8]:>8}")

    # Key comparison: memory by rank at 6912 atoms
    print(f"\n\n{'='*100}")
    print("KEY COMPARISON: Memory by rank at each system size")
    print(f"{'='*100}")
    for mode in ['energy', 'energy_forces']:
        print(f"\n--- {mode} (peak allocated GB) ---")
        header = f"{'rank':<8}"
        for sz in SUPERCELL_SIZES:
            header += f"{'%dx%dx%d' % (sz,sz,sz):>14}"
        print(header)
        print("-" * len(header))

        for rank in RANKS:
            rank_str = str(rank) if rank is not None else 'full'
            line = f"{rank_str:<8}"
            for sz in SUPERCELL_SIZES:
                sc = f'{sz}x{sz}x{sz}'
                match = [r for r in all_results
                         if r['rank'] == rank_str and r['supercell'] == sc
                         and r['mode'] == mode and r['status'] == 'OK']
                if match:
                    line += f"{match[0]['peak_allocated_gb']:>14.3f}"
                else:
                    line += f"{'OOM':>14}"
            print(line)

    # Verdict
    print(f"\n\n{'='*100}")
    target_6912 = [r for r in all_results
                   if r['n_atoms'] == 6912 and r['mode'] == 'energy_forces'
                   and r['status'] == 'OK']
    if target_6912:
        for r in target_6912:
            mem = r['peak_allocated_gb']
            f_err = r.get('f_err', '')
            print(f"rank={r['rank']}: 6912 atoms EF PASS — {mem:.3f} GB, F_err={f_err}")
    else:
        print("No rank passed 6912 atoms energy_forces")
    print(f"{'='*100}")

    # Save CSV
    csv_path = os.path.join(_this_dir, 'benchmark_lowrank_tp_results.csv')
    if all_results:
        keys = list(all_results[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nResults saved: {csv_path}")


if __name__ == '__main__':
    main()
