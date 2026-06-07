#!/usr/bin/env python3
"""
HEA Memory Scaling Benchmark — memory-opt branch
==================================================

Tests inference_forward memory savings + dtype effects on real HEA structures.

Backends:    PyTorch, TF XLA (inference mode), SavedModel
Dtypes:      float64, float32
Structures:  FCC/BCC HEA supercells (4x4x4 to 12x12x12)
Modes:       energy, energy_forces, energy_forces_stress

Key questions:
  1. Does inference_forward reduce TF memory?
  2. Does float32 significantly reduce memory?
  3. Can TF-XLA approach PyTorch's max system size?

Usage:
    python3 tf_mace/benchmark_hea_memory.py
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

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON, REF_DIR, e_threshold

TOL_E_PER_ATOM = 1e-8
TOL_E_FLOOR = 1e-6
TOL_F = 1e-5
TOL_S = 1e-4

# For float32, relax tolerances
TOL_F_F32 = 1e-3
TOL_S_F32 = 1e-2

FCC_A = 3.59
BCC_A = 2.87

SUPERCELL_SIZES = [4, 6, 8, 10, 12]

# Backend + dtype combinations
BACKEND_DTYPES = [
    ('pytorch', 'float64'),
    ('pytorch', 'float32'),
    ('tensorflow_xla', 'float64'),
    ('tensorflow_xla', 'float32'),
    ('savedmodel', 'float64'),
    ('savedmodel', 'float32'),
]

MODES = ['energy', 'energy_forces', 'energy_forces_stress']

SEED = 42

WORKER_SCRIPT = os.path.join(_this_dir, '_hea_worker.py')


# ============================================================
# HEA structure generation
# ============================================================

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
        'supercell': f'{nx}x{ny}x{nz}', 'lattice_const': a,
    }


def build_bcc_supercell(nx, ny, nz, a=BCC_A, seed=42):
    rng = np.random.RandomState(seed)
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
        'cell': cell, 'n_atoms': n_atoms, 'lattice': 'BCC',
        'supercell': f'{nx}x{ny}x{nz}', 'lattice_const': a,
    }


def build_nl_and_system(struct, r_max, seed=42):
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
    volume = np.linalg.det(cell)
    density = n_atoms / volume
    cell_sizes = np.linalg.norm(cell, axis=1)
    return {
        'positions': positions, 'edge_index': edge_index,
        'node_attrs': node_attrs, 'batch': np.zeros(n_atoms, dtype=np.int32),
        'shifts': shifts, 'unit_shifts': unit_shifts, 'cell': cell,
        'n_atoms': n_atoms, 'n_edges': n_edges, 'pbc': True,
        'lattice': struct['lattice'], 'supercell': struct['supercell'],
        'lattice_const': struct['lattice_const'],
        'avg_neighbors': n_edges / n_atoms if n_atoms > 0 else 0,
        'density': density, 'cell_sizes': cell_sizes.tolist(), 'cutoff': r_max,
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


# ============================================================
# Worker subprocess
# ============================================================

def run_worker(backend, dtype, system_data, mode, timeout=600):
    with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False) as tmp:
        json.dump(system_data, tmp)
        tmp_path = tmp.name
    try:
        proc = subprocess.run(
            [sys.executable, WORKER_SCRIPT, backend, dtype, tmp_path, mode],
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


def check_correctness(result, pt_result, n_atoms, mode, dtype_str):
    if pt_result is None or result.get('status') != 'OK':
        return 'N/A', None, None, None
    e_pass = f_pass = s_pass = True
    e_err_val = f_err_val = s_err_val = 0.0

    pt_e = np.array(pt_result.get('energy', []))
    tf_e = np.array(result.get('energy', []))
    if len(pt_e) > 0 and len(tf_e) > 0:
        e_err_val = float(np.max(np.abs(pt_e - tf_e)))
        e_pass = e_err_val < e_threshold(n_atoms)

    tol_f = TOL_F_F32 if dtype_str == 'float32' else TOL_F
    tol_s = TOL_S_F32 if dtype_str == 'float32' else TOL_S

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    if compute_force and 'forces' in result and 'forces' in pt_result:
        f_err_val = float(np.max(np.abs(np.array(result['forces']) - np.array(pt_result['forces']))))
        f_pass = f_err_val < tol_f

    compute_stress = mode == 'energy_forces_stress'
    if compute_stress and 'stress' in result and 'stress' in pt_result:
        s_err_val = float(np.max(np.abs(np.array(result['stress']) - np.array(pt_result['stress']))))
        s_pass = s_err_val < tol_s

    overall = 'PASS' if (e_pass and f_pass and s_pass) else 'FAIL'
    return overall, e_err_val, f_err_val, s_err_val


# ============================================================
# Main
# ============================================================

def main():
    config = load_checkpoint_config()
    r_max = config['r_max']

    print("=" * 130)
    print("HEA MEMORY SCALING BENCHMARK — memory-opt branch")
    print(f"Checkpoint: small MACE (H/C/N/O, 8x0e+8x1o+8x2e, correlation=3)")
    print(f"Forward mode: inference (minimal intermediates)")
    print(f"FCC a={FCC_A} Å | BCC a={BCC_A} Å | cutoff={r_max} Å")
    print(f"Supercells: {' x '.join(str(s) for s in SUPERCELL_SIZES)}")
    print(f"Backends+dtypes: {BACKEND_DTYPES}")
    print(f"Modes: {MODES}")
    print("=" * 130)

    # Build structures
    structures = []
    for lattice_fn, lattice_name in [(build_fcc_supercell, 'FCC'), (build_bcc_supercell, 'BCC')]:
        for sz in SUPERCELL_SIZES:
            struct = lattice_fn(sz, sz, sz, seed=SEED)
            system = build_nl_and_system(struct, r_max, seed=SEED)
            structures.append(system)

    # Structure summary
    print(f"\n{'─'*130}")
    print("STRUCTURE SUMMARY")
    print(f"{'─'*130}")
    print(f"{'lattice':<8} {'supercell':<12} {'N_atoms':>8} {'N_edges':>10} {'avg_nbrs':>10} "
          f"{'cutoff':>8} {'density':>10} {'cell_size':>30}")
    print("-" * 130)
    for s in structures:
        cell_str = ' x '.join(f'{c:.2f}' for c in s['cell_sizes'])
        print(f"{s['lattice']:<8} {s['supercell']:<12} {s['n_atoms']:>8} {s['n_edges']:>10} "
              f"{s['avg_neighbors']:>10.2f} {s['cutoff']:>8.1f} {s['density']:>10.6f} {cell_str:>30}")

    all_results = []

    for system in structures:
        lattice = system['lattice']
        supercell = system['supercell']
        n_atoms = system['n_atoms']
        n_edges = system['n_edges']
        avg_nbrs = system['avg_neighbors']
        density = system['density']
        cell_str = ' x '.join(f'{c:.2f}' for c in system['cell_sizes'])
        system_data = _make_system_data(system)

        for mode in MODES:
            print(f"\n{'─'*130}")
            print(f"  [{lattice} {supercell}] N={n_atoms}  edges={n_edges}  avg_nbrs={avg_nbrs:.1f}  mode={mode}")

            # PyTorch float64 as reference
            pt_ref_f64 = None
            pt_ref_f32 = None

            for backend, dtype_str in BACKEND_DTYPES:
                # Skip stress for XLA (known unsupported)
                if backend == 'tensorflow_xla' and mode == 'energy_forces_stress':
                    print(f"    [{backend:<20} {dtype_str:<8}] SKIP (XLA stress unsupported)")
                    all_results.append({
                        'backend': backend, 'dtype': dtype_str,
                        'lattice': lattice, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(avg_nbrs, 2), 'cutoff': r_max,
                        'density': round(density, 6), 'cell_size_A': cell_str,
                        'mode': mode,
                        'peak_allocated_gb': '', 'peak_reserved_gb': '',
                        'time_ms': '', 'compile_ms': '',
                        'e_err': '', 'f_err': '', 's_err': '',
                        'correctness': '', 'status': 'SKIP',
                    })
                    continue

                print(f"    [{backend:<20} {dtype_str:<8}] ", end='', flush=True)
                result = run_worker(backend, dtype_str, system_data, mode)

                status = result.get('status', 'UNKNOWN')
                if status == 'OK':
                    alloc_gb = result.get('peak_allocated_gb', -1)
                    resv_gb = result.get('peak_reserved_gb', -1)
                    time_ms = result.get('time_ms', -1)
                    compile_ms = result.get('compile_ms', 0)

                    # Reference for correctness
                    if backend == 'pytorch' and dtype_str == 'float64':
                        pt_ref_f64 = result
                    elif backend == 'pytorch' and dtype_str == 'float32':
                        pt_ref_f32 = result

                    ref = pt_ref_f64 if dtype_str == 'float64' else pt_ref_f32
                    corr, e_err, f_err, s_err = check_correctness(
                        result, ref, n_atoms, mode, dtype_str)

                    e_str = f"{e_err:.2e}" if e_err is not None else '-'
                    f_str = f"{f_err:.2e}" if f_err is not None else '-'
                    s_str = f"{s_err:.2e}" if s_err is not None else '-'

                    print(f"alloc={alloc_gb:.3f}GB  resv={resv_gb:.3f}GB"
                          f"  t={time_ms:.1f}ms  compile={compile_ms:.0f}ms"
                          f"  E={e_str} F={f_str} S={s_str} [{corr}]")

                    row = {
                        'backend': backend, 'dtype': dtype_str,
                        'lattice': lattice, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(avg_nbrs, 2), 'cutoff': r_max,
                        'density': round(density, 6), 'cell_size_A': cell_str,
                        'mode': mode,
                        'peak_allocated_gb': alloc_gb, 'peak_reserved_gb': resv_gb,
                        'time_ms': round(time_ms, 1), 'compile_ms': compile_ms,
                        'e_err': e_err if e_err is not None else '',
                        'f_err': f_err if f_err is not None else '',
                        's_err': s_err if s_err is not None else '',
                        'correctness': corr,
                        'status': 'OK' if corr == 'PASS' else ('INVALID' if corr == 'FAIL' else corr),
                    }
                    all_results.append(row)
                elif status == 'OOM':
                    print("OOM")
                    all_results.append({
                        'backend': backend, 'dtype': dtype_str,
                        'lattice': lattice, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(avg_nbrs, 2), 'cutoff': r_max,
                        'density': round(density, 6), 'cell_size_A': cell_str,
                        'mode': mode,
                        'peak_allocated_gb': '', 'peak_reserved_gb': '',
                        'time_ms': '', 'compile_ms': '',
                        'e_err': '', 'f_err': '', 's_err': '',
                        'correctness': '', 'status': 'OOM',
                    })
                else:
                    err = result.get('error', 'unknown')[:120]
                    print(f"ERR: {err}")
                    all_results.append({
                        'backend': backend, 'dtype': dtype_str,
                        'lattice': lattice, 'supercell': supercell,
                        'n_atoms': n_atoms, 'n_edges': n_edges,
                        'avg_neighbors': round(avg_nbrs, 2), 'cutoff': r_max,
                        'density': round(density, 6), 'cell_size_A': cell_str,
                        'mode': mode,
                        'peak_allocated_gb': '', 'peak_reserved_gb': '',
                        'time_ms': '', 'compile_ms': '',
                        'e_err': '', 'f_err': '', 's_err': '',
                        'correctness': '', 'status': f'ERROR: {err}',
                    })

    # ============================================================
    # Output
    # ============================================================
    print(f"\n\n{'='*130}")
    print("HEA MEMORY SCALING RESULTS")
    print(f"{'='*130}")

    for mode in MODES:
        print(f"\n--- {mode} ---")
        header = (f"{'backend':<20} {'dtype':<8} {'lattice':<6} {'supercell':<10} "
                  f"{'N_atoms':>8} {'N_edges':>10} {'avg_nbrs':>9} "
                  f"{'alloc_GB':>10} {'resv_GB':>10} {'time_ms':>10} {'status':>8}")
        print(header)
        print("-" * len(header))
        for r in all_results:
            if r['mode'] != mode:
                continue
            if r['status'] == 'OK':
                print(f"{r['backend']:<20} {r['dtype']:<8} {r['lattice']:<6} {r['supercell']:<10} "
                      f"{r['n_atoms']:>8} {r['n_edges']:>10} {r['avg_neighbors']:>9.2f} "
                      f"{r['peak_allocated_gb']:>10.3f} {r['peak_reserved_gb']:>10.3f} "
                      f"{r['time_ms']:>10.1f} {'OK':>8}")
            else:
                print(f"{r['backend']:<20} {r['dtype']:<8} {r['lattice']:<6} {r['supercell']:<10} "
                      f"{r['n_atoms']:>8} {r['n_edges']:>10} {r['avg_neighbors']:>9.2f} "
                      f"{'':>10} {'':>10} {'':>10} {r['status'][:8]:>8}")

    # Memory comparison table: inference vs debug (float64 only)
    print(f"\n\n{'='*130}")
    print("MEMORY COMPARISON — PEAK ALLOCATED (GB) by backend/dtype/supercell")
    print(f"{'='*130}")
    for mode in MODES:
        for lattice in ['FCC', 'BCC']:
            print(f"\n--- {mode} {lattice} ---")
            header = f"{'backend dtype':<28}"
            for sz in SUPERCELL_SIZES:
                sc = f'{sz}x{sz}x{sz}'
                header += f"{sc:>14}"
            print(header)
            print("-" * len(header))

            for backend, dtype_str in BACKEND_DTYPES:
                label = f"{backend} {dtype_str}"
                line = f"{label:<28}"
                for sz in SUPERCELL_SIZES:
                    sc = f'{sz}x{sz}x{sz}'
                    match = [r for r in all_results
                             if r['backend'] == backend and r['dtype'] == dtype_str
                             and r['lattice'] == lattice and r['supercell'] == sc
                             and r['mode'] == mode]
                    if match and match[0]['status'] == 'OK':
                        val = match[0]['peak_allocated_gb']
                        line += f"{val:>14.3f}"
                    elif match and match[0]['status'] == 'OOM':
                        line += f"{'OOM':>14}"
                    elif match and match[0]['status'] == 'SKIP':
                        line += f"{'SKIP':>14}"
                    elif match:
                        line += f"{'ERR':>14}"
                    else:
                        line += f"{'—':>14}"
                print(line)
            print()

    # Key comparison: float64 vs float32 memory ratio
    print(f"\n\n{'='*130}")
    print("FLOAT32 vs FLOAT64 MEMORY RATIO (peak allocated)")
    print(f"{'='*130}")
    for mode in ['energy', 'energy_forces']:
        for lattice in ['FCC']:
            print(f"\n--- {mode} {lattice} ---")
            header = f"{'backend':<20}"
            for sz in SUPERCELL_SIZES:
                sc = f'{sz}x{sz}x{sz}'
                header += f"{sc:>14}"
            print(header)
            print("-" * len(header))

            for backend in ['pytorch', 'tensorflow_xla', 'savedmodel']:
                line = f"{backend:<20}"
                for sz in SUPERCELL_SIZES:
                    sc = f'{sz}x{sz}x{sz}'
                    f64 = [r for r in all_results
                           if r['backend'] == backend and r['dtype'] == 'float64'
                           and r['lattice'] == lattice and r['supercell'] == sc
                           and r['mode'] == mode and r['status'] == 'OK']
                    f32 = [r for r in all_results
                           if r['backend'] == backend and r['dtype'] == 'float32'
                           and r['lattice'] == lattice and r['supercell'] == sc
                           and r['mode'] == mode and r['status'] == 'OK']
                    if f64 and f32:
                        ratio = f32[0]['peak_allocated_gb'] / f64[0]['peak_allocated_gb']
                        line += f"{ratio:>14.2f}"
                    else:
                        line += f"{'—':>14}"
                print(line)

    # Save CSV
    csv_path = os.path.join(_this_dir, 'benchmark_hea_memory_results.csv')
    if all_results:
        keys = list(all_results[0].keys())
        with open(csv_path, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
            writer.writeheader()
            writer.writerows(all_results)
        print(f"\nResults saved: {csv_path}")

    print("\n" + "=" * 130)
    print("HEA MEMORY BENCHMARK COMPLETE")
    print("=" * 130)


if __name__ == '__main__':
    main()
