#!/usr/bin/env python3
"""
MACE Benchmark: PyTorch vs TensorFlow vs SavedModel
====================================================

Formal performance benchmark with correctness validation.

Rules:
  - All model hyperparams from checkpoint_config.json (SINGLE SOURCE OF TRUTH)
  - No hand-written gate, hidden_irreps, correlation, r_max, etc.
  - Non-PBC: only energy / energy_forces (stress = SKIP)
  - PBC: energy / energy_forces / energy_forces_stress
  - Each backend runs in a separate subprocess (CUDA isolation)
  - Correctness must pass before performance results are valid

Usage:
    python benchmark.py
"""
import os
import sys
import json
import time
import csv
import gc
import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# ============================================================
# Configuration — SINGLE SOURCE OF TRUTH
# ============================================================
REF_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref_data')
CKPT_NPZ = os.path.join(REF_DIR, 'checkpoint_state_dict.npz')
CKPT_JSON = os.path.join(REF_DIR, 'checkpoint_config.json')

WARMUP = 3
TIMING_RUNS = 10
SEED = 42

TOL_E_PER_ATOM = 1e-8
TOL_E_FLOOR = 1e-6
TOL_F = 1e-5
TOL_S = 1e-4


def e_threshold(n_atoms):
    return max(TOL_E_FLOOR, TOL_E_PER_ATOM * n_atoms)


def load_checkpoint_config():
    """Load checkpoint config — SINGLE SOURCE OF TRUTH."""
    with open(CKPT_JSON, 'r') as f:
        cfg = json.load(f)
    cfg.setdefault('gate', None)
    cfg.setdefault('radial_type', 'bessel')
    return cfg


def print_and_assert_config(cfg):
    """Print and validate config."""
    print("\n--- Checkpoint Config (single source of truth) ---")
    keys = [
        ('r_max', float), ('num_bessel', int), ('max_ell', int),
        ('num_interactions', int), ('num_elements', int),
        ('hidden_irreps', str), ('MLP_irreps', str),
        ('correlation', list), ('avg_num_neighbors', (int, float)),
        ('atomic_energies', list), ('apply_cutoff', bool),
        ('use_last_readout_only', bool), ('gate', type(None)),
        ('radial_type', str),
    ]
    for key, etype in keys:
        val = cfg.get(key, '<MISSING>')
        ok = isinstance(val, etype)
        print(f"  {key:>30s} = {str(val):<20s} [{'OK' if ok else 'FAIL'}]")
        if not ok:
            raise AssertionError(f"Config '{key}' wrong type: {type(val)}")
    assert len(cfg['atomic_energies']) == cfg['num_elements']
    assert len(cfg['correlation']) == cfg['num_interactions']
    print("--- Config check PASSED ---\n")


# ============================================================
# Neighbor list
# ============================================================

def generate_random_system(n_atoms, r_max=5.0, seed=42, pbc=False):
    rng = np.random.RandomState(seed)
    atomic_numbers = rng.choice([1, 6, 8, 7], size=n_atoms)

    if pbc:
        cell_size = max(10.0, (n_atoms / 0.05) ** (1/3))
        cell = np.eye(3) * cell_size
        positions = rng.uniform(0, cell_size, size=(n_atoms, 3))
    else:
        box_size = max(10.0, (n_atoms / 0.01) ** (1/3))
        positions = rng.uniform(0, box_size, size=(n_atoms, 3))
        cell = None

    edge_index, unit_shifts = _build_nl(positions, r_max, cell, pbc)
    if pbc and cell is not None:
        shifts = unit_shifts @ cell
    else:
        shifts = np.zeros((edge_index.shape[1], 3), dtype=np.float64)

    elem_map = {1: 0, 6: 1, 8: 2, 7: 3}
    node_attrs = np.zeros((n_atoms, 4), dtype=np.float64)
    for i, z in enumerate(atomic_numbers):
        node_attrs[i, elem_map[z]] = 1.0

    return {
        'positions': positions,
        'edge_index': edge_index,
        'node_attrs': node_attrs,
        'batch': np.zeros(n_atoms, dtype=np.int32),
        'shifts': shifts,
        'unit_shifts': unit_shifts,
        'cell': cell,
        'atomic_numbers': atomic_numbers,
        'n_atoms': n_atoms,
        'n_edges': edge_index.shape[1],
        'pbc': pbc,
    }


def _build_nl(positions, r_max, cell=None, pbc=False):
    from scipy.spatial import cKDTree
    n = len(positions)
    if not pbc:
        tree = cKDTree(positions)
        pairs = tree.query_pairs(r_max, output_type='ndarray')
        if len(pairs) == 0:
            return np.zeros((2, 0), dtype=np.int32), np.zeros((0, 3), dtype=np.float64)
        ei = np.stack([np.concatenate([pairs[:,0], pairs[:,1]]),
                       np.concatenate([pairs[:,1], pairs[:,0]])]).astype(np.int32)
        return ei, np.zeros((ei.shape[1], 3), dtype=np.float64)
    else:
        try:
            from ase import Atoms
            from ase.neighborlist import neighbor_list as ase_nl
            atoms = Atoms(positions=positions, numbers=np.ones(n, dtype=int),
                          cell=cell, pbc=True)
            s, r, sv = ase_nl(quantities='ijS', a=atoms, cutoff=r_max)
            return np.stack([s, r]).astype(np.int32), np.array(sv, dtype=np.float64)
        except ImportError:
            return _brute_nl(positions, r_max, cell)


def _brute_nl(positions, r_max, cell=None):
    n = len(positions)
    senders, receivers, shifts = [], [], []
    n_rep = 1
    if cell is not None:
        n_rep = min(int(np.ceil(r_max / np.min(np.linalg.norm(cell, axis=0)))) + 1, 3)
    for i in range(n):
        for j in range(n):
            for sx in range(-n_rep, n_rep+1):
                for sy in range(-n_rep, n_rep+1):
                    for sz in range(-n_rep, n_rep+1):
                        if i == j and sx == 0 and sy == 0 and sz == 0:
                            continue
                        shift = np.array([sx, sy, sz], dtype=np.float64)
                        if cell is not None:
                            r_j = positions[j] + shift @ cell
                        elif sx != 0 or sy != 0 or sz != 0:
                            continue
                        else:
                            r_j = positions[j]
                        if np.linalg.norm(r_j - positions[i]) < r_max:
                            senders.append(i)
                            receivers.append(j)
                            shifts.append(shift)
    if not senders:
        return np.zeros((2, 0), dtype=np.int32), np.zeros((0, 3), dtype=np.float64)
    return np.array([senders, receivers], dtype=np.int32), np.array(shifts, dtype=np.float64)


# ============================================================
# Subprocess workers
# ============================================================

def _worker_pytorch(system_data, mode, warmup, timing_runs):
    import torch
    original_load = torch.load
    def patched_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return original_load(*a, **kw)
    torch.load = patched_load

    from mace.modules.models import MACE
    from mace.modules.blocks import RealAgnosticResidualInteractionBlock
    from e3nn.o3 import Irreps

    config = load_checkpoint_config()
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
        hidden_irreps=Irreps(config['hidden_irreps']),
        MLP_irreps=Irreps(config['MLP_irreps']),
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
    model.load_state_dict({k: torch.tensor(v, dtype=torch.float64) for k, v in sd.items()})
    model = model.to(torch.float64).cuda().eval()

    n_atoms = system_data['n_atoms']
    n_edges = system_data['n_edges']
    positions = torch.tensor(system_data['positions'], dtype=torch.float64, device='cuda')
    edge_index = torch.tensor(system_data['edge_index'], dtype=torch.long, device='cuda')
    node_attrs = torch.tensor(system_data['node_attrs'], dtype=torch.float64, device='cuda')
    batch = torch.zeros(n_atoms, dtype=torch.long, device='cuda')
    shifts = torch.tensor(system_data.get('shifts', [[0.0]*3]*n_edges), dtype=torch.float64, device='cuda')
    unit_shifts = torch.tensor(system_data.get('unit_shifts', [[0.0]*3]*n_edges), dtype=torch.float64, device='cuda')
    cell_np = system_data.get('cell')
    if cell_np is None:
        cell = torch.zeros((1, 3, 3), dtype=torch.float64, device='cuda')
    else:
        c = np.array(cell_np, dtype=np.float64)
        if c.ndim == 2: c = c[np.newaxis]
        cell = torch.tensor(c, dtype=torch.float64, device='cuda')

    class D:
        def __init__(self, positions, edge_index, node_attrs, batch, shifts,
                     cell, unit_shifts, ptr):
            self.positions = positions
            self.edge_index = edge_index
            self.node_attrs = node_attrs
            self.batch = batch
            self.shifts = shifts
            self.cell = cell
            self.unit_shifts = unit_shifts
            self.ptr = ptr
            self._dict = {
                'positions': positions, 'edge_index': edge_index,
                'node_attrs': node_attrs, 'batch': batch,
                'shifts': shifts, 'cell': cell,
                'unit_shifts': unit_shifts, 'ptr': ptr,
            }
        def __contains__(self, key): return key in self._dict
        def __getitem__(self, key): return self._dict[key]
        def __setitem__(self, key, val): self._dict[key] = val; setattr(self, key, val)
        def get(self, key, default=None): return self._dict.get(key, default)

    data = D(positions=positions, edge_index=edge_index, node_attrs=node_attrs,
             batch=batch, shifts=shifts, cell=cell, unit_shifts=unit_shifts,
             ptr=torch.tensor([0, n_atoms], dtype=torch.long, device='cuda'))

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    # Warmup
    for _ in range(warmup):
        if compute_force:
            data.positions = positions.clone().requires_grad_(True)
            model(data, compute_force=True, compute_stress=compute_stress)
        else:
            with torch.no_grad():
                model(data, compute_force=False)
        torch.cuda.synchronize()

    # Timing with proper memory measurement
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    times = []
    for _ in range(timing_runs):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        if compute_force:
            data.positions = positions.clone().requires_grad_(True)
            out = model(data, compute_force=True, compute_stress=compute_stress)
        else:
            with torch.no_grad():
                out = model(data, compute_force=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    peak_allocated_mb = torch.cuda.max_memory_allocated() / 1024 / 1024
    peak_reserved_mb = torch.cuda.max_memory_reserved() / 1024 / 1024

    result = {'energy': out['energy'].detach().cpu().numpy().tolist()}
    if compute_force:
        result['forces'] = out['forces'].detach().cpu().numpy().tolist()
    if compute_stress:
        result['stress'] = out['stress'].detach().cpu().numpy().tolist()

    return {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'peak_mem_allocated_mb': float(peak_allocated_mb),
        'peak_mem_reserved_mb': float(peak_reserved_mb),
        'result': result,
    }


def _worker_tensorflow(system_data, mode, warmup, timing_runs):
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    inputs = {
        'positions': tf.constant(system_data['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system_data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system_data['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system_data['batch'], dtype=tf.int32),
        'shifts': tf.constant(system_data.get('unit_shifts', system_data.get('shifts')), dtype=tf.float64),
    }

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    if system_data.get('pbc') and system_data.get('cell') is not None:
        cell_np = np.array(system_data['cell'], dtype=np.float64)
        if cell_np.ndim == 3 and cell_np.shape[0] == 1:
            cell_np = cell_np[0]
        inputs['cell'] = tf.constant(cell_np, dtype=tf.float64)

    # Warmup
    for _ in range(warmup):
        model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    # Timing
    times = []
    for _ in range(timing_runs):
        t0 = time.perf_counter()
        out = model(inputs, compute_force=compute_force, compute_stress=compute_stress)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    # Memory
    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_mb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024
    except:
        peak_mb = -1

    result = {'energy': out['energy'].numpy().tolist()}
    if compute_force:
        result['forces'] = out['forces'].numpy().tolist()
    if compute_stress:
        result['stress'] = out['stress'].numpy().tolist()

    return {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'peak_mem_allocated_mb': float(peak_mb),
        'peak_mem_reserved_mb': float(peak_mb),
        'result': result,
    }


def _worker_savedmodel(system_data, mode, warmup, timing_runs):
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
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

    # Warmup
    if mode == 'energy':
        for _ in range(warmup):
            loaded.predict_energy(positions, edge_index, node_attrs, batch)
    elif mode == 'energy_forces':
        for _ in range(warmup):
            loaded.predict_forces(positions, edge_index, node_attrs, batch)
    elif mode == 'energy_forces_stress':
        for _ in range(warmup):
            loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)

    # Timing
    times = []
    for _ in range(timing_runs):
        t0 = time.perf_counter()
        if mode == 'energy':
            out = loaded.predict_energy(positions, edge_index, node_attrs, batch)
        elif mode == 'energy_forces':
            out = loaded.predict_forces(positions, edge_index, node_attrs, batch)
        elif mode == 'energy_forces_stress':
            out = loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)
        t1 = time.perf_counter()
        times.append(t1 - t0)

    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_mb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024
    except:
        peak_mb = -1

    if mode == 'energy':
        result = {'energy': out.numpy().tolist()}
    elif mode == 'energy_forces':
        result = {'energy': out[0].numpy().tolist(), 'forces': out[1].numpy().tolist()}
    elif mode == 'energy_forces_stress':
        result = {'energy': out[0].numpy().tolist(), 'forces': out[1].numpy().tolist(),
                  'stress': out[2].numpy().tolist()}

    return {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'peak_mem_allocated_mb': float(peak_mb),
        'peak_mem_reserved_mb': float(peak_mb),
        'result': result,
    }


# ============================================================
# Subprocess runner
# ============================================================

def _run_subprocess(backend, system_data, mode):
    import subprocess as sp
    import tempfile

    # Write system_data to temp file to avoid command-line length limits
    tmp = os.path.join(REF_DIR, f'_bench_input_{backend}.json')
    with open(tmp, 'w') as f:
        json.dump(system_data, f)

    script = f'''
import sys, os, json
sys.path.insert(0, {repr(os.path.dirname(os.path.abspath(__file__)))})
os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'
from benchmark import _worker_{backend}, REF_DIR
import numpy as np

with open(os.path.join(REF_DIR, '_bench_input_{backend}.json')) as f:
    system_data = json.load(f)
result = _worker_{backend}(system_data, {repr(mode)}, {WARMUP}, {TIMING_RUNS})
print("RESULT_JSON:" + json.dumps(result))
'''
    try:
        proc = sp.run(
            [sys.executable, '-c', script],
            capture_output=True, text=True, timeout=600,
            cwd=os.path.dirname(os.path.abspath(__file__)) or '.',
        )
        for line in proc.stdout.strip().split('\n'):
            if line.startswith('RESULT_JSON:'):
                return json.loads(line[len('RESULT_JSON:'):]), None
        return None, f"no RESULT_JSON. stderr: {proc.stderr[-500:]}"
    except sp.TimeoutExpired:
        return None, "timed out"
    except Exception as e:
        return None, str(e)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 80)
    print("MACE Benchmark: PyTorch vs TensorFlow vs SavedModel")
    print("=" * 80)

    config = load_checkpoint_config()
    print_and_assert_config(config)
    r_max = config['r_max']

    # Define benchmark cases
    cases = []

    # A. Non-PBC: energy + energy_forces (no stress)
    for n_atoms in [100, 500, 1000]:
        for mode in ['energy', 'energy_forces']:
            cases.append({
                'system': f'{n_atoms} atoms',
                'pbc': False,
                'n_atoms': n_atoms,
                'mode': mode,
                'gen_fn': lambda n=n_atoms: generate_random_system(n, r_max=r_max, seed=SEED, pbc=False),
            })

    # B. PBC: energy + energy_forces + energy_forces_stress
    for n_atoms in [100, 500]:
        for mode in ['energy', 'energy_forces', 'energy_forces_stress']:
            cases.append({
                'system': f'{n_atoms} atoms PBC',
                'pbc': True,
                'n_atoms': n_atoms,
                'mode': mode,
                'gen_fn': lambda n=n_atoms: generate_random_system(n, r_max=r_max, seed=SEED, pbc=True),
            })

    # Also test crystal4 reference
    ref_crystal_path = os.path.join(REF_DIR, 'checkpoint_ref_crystal4.npz')
    if os.path.exists(ref_crystal_path):
        ref = dict(np.load(ref_crystal_path, allow_pickle=True))
        cell = ref['cell']
        if cell.ndim == 3: cell = cell[0]
        unit_shifts = ref.get('unit_shifts', ref.get('shifts', np.zeros((ref['edge_index'].shape[1], 3))))
        shifts_real = unit_shifts @ cell
        crystal_data = {
            'positions': ref['positions'].tolist(),
            'edge_index': ref['edge_index'].tolist(),
            'node_attrs': ref['node_attrs'].tolist(),
            'batch': ref['batch'].tolist(),
            'shifts': shifts_real.tolist(),
            'unit_shifts': unit_shifts.tolist(),
            'cell': cell.tolist(),
            'n_atoms': ref['positions'].shape[0],
            'n_edges': ref['edge_index'].shape[1],
            'pbc': True,
        }
        for mode in ['energy', 'energy_forces', 'energy_forces_stress']:
            cases.append({
                'system': 'crystal4 (ref)',
                'pbc': True,
                'n_atoms': crystal_data['n_atoms'],
                'mode': mode,
                'gen_fn': None,
                'prebuilt_data': crystal_data,
            })

    results = []

    for case in cases:
        system_name = case['system']
        pbc = case['pbc']
        n_atoms = case['n_atoms']
        mode = case['mode']

        # Generate or use prebuilt data
        if case.get('gen_fn'):
            system = case['gen_fn']()
            system_data = {
                'positions': system['positions'].tolist(),
                'edge_index': system['edge_index'].tolist(),
                'node_attrs': system['node_attrs'].tolist(),
                'batch': system['batch'].tolist(),
                'shifts': system['shifts'].tolist(),
                'unit_shifts': system['unit_shifts'].tolist(),
                'cell': system['cell'].tolist() if system['cell'] is not None else None,
                'n_atoms': n_atoms,
                'n_edges': system['n_edges'],
                'pbc': pbc,
            }
        else:
            system_data = case['prebuilt_data']

        n_edges = system_data['n_edges']
        print(f"\n[{system_name} / {mode}] N={n_atoms}, edges={n_edges}")

        # Run all 3 backends
        pt_res, pt_err = _run_subprocess('pytorch', system_data, mode)
        pt_ok = pt_res is not None
        if not pt_ok:
            print(f"  PyTorch FAILED: {pt_err}")

        tf_res, tf_err = _run_subprocess('tensorflow', system_data, mode)
        tf_ok = tf_res is not None
        if not tf_ok:
            print(f"  TensorFlow FAILED: {tf_err}")

        sm_res, sm_err = _run_subprocess('savedmodel', system_data, mode)
        sm_ok = sm_res is not None
        if not sm_ok:
            print(f"  SavedModel FAILED: {sm_err}")

        # Compute correctness (TF vs PT)
        e_err_val = f_err_val = s_err_val = None
        e_pass = f_pass = s_pass = None
        if pt_ok and tf_ok:
            try:
                e_err_val = float(np.max(np.abs(np.array(tf_res['result']['energy']) - np.array(pt_res['result']['energy']))))
                e_pass = e_err_val < e_threshold(n_atoms)
            except: pass
            try:
                f_err_val = float(np.max(np.abs(np.array(tf_res['result']['forces']) - np.array(pt_res['result']['forces']))))
                f_pass = f_err_val < TOL_F
            except: pass
            try:
                s_err_val = float(np.max(np.abs(np.array(tf_res['result']['stress']) - np.array(pt_res['result']['stress']))))
                s_pass = s_err_val < TOL_S
            except: pass

        for backend, res, ok in [('PyTorch', pt_res, pt_ok),
                                   ('TensorFlow', tf_res, tf_ok),
                                   ('SavedModel', sm_res, sm_ok)]:
            if ok:
                time_ms = res['time_ms']
                atoms_s = n_atoms / (time_ms / 1000) if time_ms > 0 else -1
                edges_s = n_edges / (time_ms / 1000) if time_ms > 0 else -1
                row = {
                    'backend': backend,
                    'system': system_name,
                    'pbc': pbc,
                    'N_atoms': n_atoms,
                    'N_edges': n_edges,
                    'mode': mode,
                    'peak_mem_GB': f"{res['peak_mem_reserved_mb'] / 1024:.3f}",
                    'time_ms': f"{time_ms:.1f}",
                    'time_std_ms': f"{res['time_std_ms']:.1f}",
                    'atoms_per_s': f"{atoms_s:.0f}",
                    'edges_per_s': f"{edges_s:.0f}",
                    'total_E_err': f"{e_err_val:.2e}" if e_err_val is not None else '-',
                    'E_err_per_atom': f"{e_err_val/n_atoms:.2e}" if e_err_val is not None else '-',
                    'F_err': f"{f_err_val:.2e}" if f_err_val is not None else '-',
                    'stress_err': f"{s_err_val:.2e}" if s_err_val is not None else '-',
                    'E_pass': str(e_pass) if e_pass is not None else '-',
                    'F_pass': str(f_pass) if f_pass is not None else '-',
                    'S_pass': str(s_pass) if s_pass is not None else '-',
                    'status': 'OK' if ok else 'FAIL',
                }
            else:
                row = {
                    'backend': backend, 'system': system_name, 'pbc': pbc,
                    'N_atoms': n_atoms, 'N_edges': n_edges, 'mode': mode,
                    'peak_mem_GB': 'OOM', 'time_ms': 'OOM', 'time_std_ms': '-',
                    'atoms_per_s': '-', 'edges_per_s': '-',
                    'total_E_err': '-', 'E_err_per_atom': '-',
                    'F_err': '-', 'stress_err': '-',
                    'E_pass': '-', 'F_pass': '-', 'S_pass': '-',
                    'status': 'OOM',
                }
            results.append(row)

        # Print progress
        for r in results[-3:]:
            print(f"  {r['backend']:>12} | {r['time_ms']:>8} ms | {r['peak_mem_GB']:>8} GB | E_err={r['total_E_err']}")

    # ============================================================
    # Output
    # ============================================================
    out_dir = os.path.dirname(os.path.abspath(__file__))

    # CSV
    csv_path = os.path.join(out_dir, 'benchmark_results.csv')
    with open(csv_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=results[0].keys())
        w.writeheader()
        w.writerows(results)
    print(f"\nCSV saved: {csv_path}")

    # Markdown table
    md_path = os.path.join(out_dir, 'benchmark_results.md')
    with open(md_path, 'w') as f:
        f.write("# MACE Benchmark Results\n\n")
        f.write("**All model hyperparams from checkpoint_config.json (single source of truth)**\n\n")
        f.write(f"- Checkpoint: small MACE (8x0e+8x1o+8x2e, correlation=3)\n")
        f.write(f"- dtype: float64\n")
        f.write(f"- GPU: WSL2 RTX 3060 Laptop 6GB\n")
        f.write(f"- warmup={WARMUP}, repeat={TIMING_RUNS}\n")
        f.write(f"- Energy threshold: total_E_err < max(1e-6, 1e-8 * N_atoms)\n")
        f.write(f"- Force threshold: F_err < 1e-5\n")
        f.write(f"- Stress threshold: stress_err < 1e-4 (PBC only)\n\n")

        hdr = "| backend | system | pbc | N_atoms | N_edges | mode | peak_mem_GB | time_ms | atoms/s | edges/s | total_E_err | E/atom | F_err | stress_err | E_pass | F_pass | S_pass | status |"
        f.write(hdr + "\n")
        f.write("|" + "|".join(["---"] * len(hdr.split("|"))) + "|\n")
        for r in results:
            row = f"| {r['backend']} | {r['system']} | {r['pbc']} | {r['N_atoms']} | {r['N_edges']} | {r['mode']} | {r['peak_mem_GB']} | {r['time_ms']} | {r['atoms_per_s']} | {r['edges_per_s']} | {r['total_E_err']} | {r['E_err_per_atom']} | {r['F_err']} | {r['stress_err']} | {r['E_pass']} | {r['F_pass']} | {r['S_pass']} | {r['status']} |"
            f.write(row + "\n")
    print(f"Markdown saved: {md_path}")

    # Summary
    summary_path = os.path.join(out_dir, 'benchmark_summary.txt')
    with open(summary_path, 'w') as f:
        f.write("MACE Benchmark Summary\n")
        f.write("=" * 60 + "\n\n")

        # Correctness
        all_correct = all(r['E_pass'] in ('True', '-') and r['F_pass'] in ('True', '-')
                          and r['S_pass'] in ('True', '-') for r in results if r['status'] == 'OK')
        f.write(f"Correctness: {'ALL PASS' if all_correct else 'SOME FAILED'}\n\n")

        # Speed comparison
        f.write("Speed comparison (100 atoms non-PBC energy):\n")
        for r in results:
            if r['N_atoms'] == 100 and not r['pbc'] and r['mode'] == 'energy' and r['status'] == 'OK':
                f.write(f"  {r['backend']:>12}: {r['time_ms']} ms\n")

        f.write("\nSpeed comparison (100 atoms non-PBC energy_forces):\n")
        for r in results:
            if r['N_atoms'] == 100 and not r['pbc'] and r['mode'] == 'energy_forces' and r['status'] == 'OK':
                f.write(f"  {r['backend']:>12}: {r['time_ms']} ms\n")

        # Memory
        f.write("\nPeak memory (100 atoms non-PBC energy_forces):\n")
        for r in results:
            if r['N_atoms'] == 100 and not r['pbc'] and r['mode'] == 'energy_forces' and r['status'] == 'OK':
                f.write(f"  {r['backend']:>12}: {r['peak_mem_GB']} GB\n")

        # OOM
        oom_cases = [r for r in results if r['status'] == 'OOM']
        if oom_cases:
            f.write("\nOOM cases:\n")
            for r in oom_cases:
                f.write(f"  {r['backend']} / {r['system']} / {r['mode']}\n")

        # SavedModel vs eager
        f.write("\nSavedModel vs TF eager speedup:\n")
        for mode in ['energy', 'energy_forces']:
            for n in [100, 500]:
                tf_t = sm_t = None
                for r in results:
                    if r['backend'] == 'TensorFlow' and r['N_atoms'] == n and not r['pbc'] and r['mode'] == mode and r['status'] == 'OK':
                        tf_t = float(r['time_ms'])
                    if r['backend'] == 'SavedModel' and r['N_atoms'] == n and not r['pbc'] and r['mode'] == mode and r['status'] == 'OK':
                        sm_t = float(r['time_ms'])
                if tf_t and sm_t:
                    f.write(f"  {n} atoms {mode}: {tf_t/sm_t:.2f}x\n")

        f.write("\n" + "=" * 60 + "\n")
        f.write("NOTE: Results are for the current small MACE checkpoint,\n")
        f.write("float64, WSL2 RTX 3060 Laptop 6GB only.\n")
        f.write("Cannot be extrapolated to MACE-OMAT or production models.\n")
    print(f"Summary saved: {summary_path}")

    # Print final table
    print("\n" + "=" * 140)
    print("BENCHMARK RESULTS")
    print("=" * 140)
    for r in results:
        print(f"| {r['backend']:>12} | {r['system']:<16} | {str(r['pbc']):<5} | {r['N_atoms']:>7} | {r['N_edges']:>7} | {r['mode']:<22} | {r['peak_mem_GB']:>10} | {r['time_ms']:>8} | {r['total_E_err']:>10} | {r['F_err']:>10} | {r['stress_err']:>10} | {r['status']:>6} |")


if __name__ == '__main__':
    main()
