#!/usr/bin/env python3
"""
XLA Benchmark Worker — runs in an isolated subprocess.

Usage:
    python _xla_worker.py <backend> <system_data_json_path> <mode> <warmup> <timing_runs>

Prints a single JSON line to stdout with benchmark results.
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

# Ensure project root is on sys.path so `from benchmark import ...` works
_this_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.join(_this_dir, '..')
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON, REF_DIR


def _load_system_data(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)


def _prepare_cell(system_data):
    """Return a 2-D or 3-D float64 numpy cell array, or None."""
    cell_np = system_data.get('cell')
    if cell_np is None:
        return None
    cell_arr = np.array(cell_np, dtype=np.float64)
    if cell_arr.ndim == 3 and cell_arr.shape[0] == 1:
        cell_arr = cell_arr[0]
    return cell_arr


# ------------------------------------------------------------------
# PyTorch backend
# ------------------------------------------------------------------
def run_pytorch(system_data, mode, warmup, timing_runs):
    import torch

    # Patch torch.load for newer PyTorch versions
    _orig_load = torch.load
    def _patched_load(*a, **kw):
        kw.setdefault('weights_only', False)
        return _orig_load(*a, **kw)
    torch.load = _patched_load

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
    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    positions = torch.tensor(system_data['positions'], dtype=torch.float64, device='cuda')
    edge_index = torch.tensor(system_data['edge_index'], dtype=torch.long, device='cuda')
    node_attrs = torch.tensor(system_data['node_attrs'], dtype=torch.float64, device='cuda')
    batch = torch.zeros(n_atoms, dtype=torch.long, device='cuda')
    n_edges = system_data['n_edges']
    shifts = torch.tensor(system_data.get('shifts', [[0.0]*3]*n_edges), dtype=torch.float64, device='cuda')
    unit_shifts = torch.tensor(system_data.get('unit_shifts', [[0.0]*3]*n_edges), dtype=torch.float64, device='cuda')

    cell_arr = _prepare_cell(system_data)
    if cell_arr is None:
        cell = torch.zeros((1, 3, 3), dtype=torch.float64, device='cuda')
    else:
        c = cell_arr
        if c.ndim == 2:
            c = c[np.newaxis]
        cell = torch.tensor(c, dtype=torch.float64, device='cuda')

    class _Data:
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)
            self._dict = dict(kwargs)
        def __contains__(self, key):
            return key in self._dict
        def __getitem__(self, key):
            return self._dict[key]
        def __setitem__(self, key, val):
            self._dict[key] = val
            setattr(self, key, val)
        def get(self, key, default=None):
            return self._dict.get(key, default)

    data = _Data(
        positions=positions, edge_index=edge_index, node_attrs=node_attrs,
        batch=batch, shifts=shifts, cell=cell, unit_shifts=unit_shifts,
        ptr=torch.tensor([0, n_atoms], dtype=torch.long, device='cuda'),
    )

    # Warmup
    for _ in range(warmup):
        if compute_force:
            data.positions = positions.clone().requires_grad_(True)
            model(data, compute_force=True, compute_stress=compute_stress)
        else:
            with torch.no_grad():
                model(data, compute_force=False)
        torch.cuda.synchronize()

    # Timing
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

    peak_mem_GB = torch.cuda.max_memory_allocated() / 1024 / 1024 / 1024

    result = {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'time_median_ms': float(np.median(times) * 1000),
        'compile_ms': 0.0,
        'peak_mem_GB': float(peak_mem_GB),
        'energy': out['energy'].detach().cpu().numpy().tolist(),
    }
    if compute_force:
        result['forces'] = out['forces'].detach().cpu().numpy().tolist()
    if compute_stress:
        result['stress'] = out['stress'].detach().cpu().numpy().tolist()
    result['status'] = 'OK'
    return result


# ------------------------------------------------------------------
# TF eager backend
# ------------------------------------------------------------------
def run_tensorflow_eager(system_data, mode, warmup, timing_runs):
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    inputs = {
        'positions': tf.constant(system_data['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system_data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system_data['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system_data['batch'], dtype=tf.int32),
        'shifts': tf.constant(system_data['unit_shifts'], dtype=tf.float64),
    }
    cell_arr = _prepare_cell(system_data)
    if cell_arr is not None:
        inputs['cell'] = tf.constant(cell_arr, dtype=tf.float64)

    # Warmup
    for _ in range(warmup):
        out = model(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()

    # Timing
    times = []
    for _ in range(timing_runs):
        t0 = time.perf_counter()
        out = model(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024 / 1024
    except Exception:
        peak_gb = -1.0

    result = {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'time_median_ms': float(np.median(times) * 1000),
        'compile_ms': 0.0,
        'peak_mem_GB': float(peak_gb),
        'energy': out['energy'].numpy().tolist(),
    }
    if compute_force:
        result['forces'] = out['forces'].numpy().tolist()
    if compute_stress:
        result['stress'] = out['stress'].numpy().tolist()
    result['status'] = 'OK'
    return result


# ------------------------------------------------------------------
# TF tf.function / XLA backends
# ------------------------------------------------------------------
def run_tensorflow_compiled(system_data, mode, warmup, timing_runs, jit_compile):
    import tensorflow as tf
    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    inputs = {
        'positions': tf.constant(system_data['positions'], dtype=tf.float64),
        'edge_index': tf.constant(system_data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system_data['node_attrs'], dtype=tf.float64),
        'batch': tf.constant(system_data['batch'], dtype=tf.int32),
        'shifts': tf.constant(system_data['unit_shifts'], dtype=tf.float64),
    }
    cell_arr = _prepare_cell(system_data)
    if cell_arr is not None:
        inputs['cell'] = tf.constant(cell_arr, dtype=tf.float64)

    @tf.function(jit_compile=jit_compile)
    def compiled_fn(inputs, compute_force, compute_stress):
        return model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    # First call: triggers compilation — measure separately
    t_compile_start = time.perf_counter()
    out_warmup = compiled_fn(inputs, compute_force=compute_force, compute_stress=compute_stress)
    _ = out_warmup['energy'].numpy()
    t_compile_end = time.perf_counter()
    first_call_ms = (t_compile_end - t_compile_start) * 1000

    # Warmup (post-compile)
    for _ in range(warmup):
        out = compiled_fn(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()

    # Timing
    times = []
    for _ in range(timing_runs):
        t0 = time.perf_counter()
        out = compiled_fn(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024 / 1024
    except Exception:
        peak_gb = -1.0

    result = {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'time_median_ms': float(np.median(times) * 1000),
        'compile_ms': float(first_call_ms),
        'peak_mem_GB': float(peak_gb),
        'energy': out['energy'].numpy().tolist(),
    }
    if compute_force:
        result['forces'] = out['forces'].numpy().tolist()
    if compute_stress:
        result['stress'] = out['stress'].numpy().tolist()
    result['status'] = 'OK'
    return result


# ------------------------------------------------------------------
# SavedModel backend
# ------------------------------------------------------------------
def run_savedmodel(system_data, mode, warmup, timing_runs):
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

    positions = tf.constant(system_data['positions'], dtype=tf.float64)
    edge_index = tf.constant(system_data['edge_index'], dtype=tf.int32)
    node_attrs = tf.constant(system_data['node_attrs'], dtype=tf.float64)
    batch = tf.constant(system_data['batch'], dtype=tf.int32)
    shifts = tf.constant(system_data['unit_shifts'], dtype=tf.float64)

    cell_np = system_data.get('cell')
    if cell_np is None:
        cell_np = np.eye(3, dtype=np.float64)
    cell_arr = np.array(cell_np, dtype=np.float64)
    if cell_arr.ndim == 2:
        cell_arr = cell_arr[np.newaxis]
    cell_batch = tf.constant(cell_arr, dtype=tf.float64)

    compute_force = mode in ('energy_forces', 'energy_forces_stress')
    compute_stress = mode == 'energy_forces_stress'

    # Warmup
    for _ in range(warmup):
        if mode == 'energy':
            e = loaded.predict_energy(positions, edge_index, node_attrs, batch)
            _ = e.numpy()
        elif mode == 'energy_forces':
            e, f = loaded.predict_forces(positions, edge_index, node_attrs, batch)
            _ = e.numpy()
        else:
            e, f, s, v = loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)
            _ = e.numpy()

    # Timing
    times = []
    for _ in range(timing_runs):
        t0 = time.perf_counter()
        if mode == 'energy':
            e = loaded.predict_energy(positions, edge_index, node_attrs, batch)
            _ = e.numpy()
        elif mode == 'energy_forces':
            e, f = loaded.predict_forces(positions, edge_index, node_attrs, batch)
            _ = e.numpy()
        else:
            e, f, s, v = loaded.predict_stress(positions, edge_index, node_attrs, batch, shifts, cell_batch)
            _ = e.numpy()
        t1 = time.perf_counter()
        times.append(t1 - t0)

    try:
        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', mem_info.get('current', 0)) / 1024 / 1024 / 1024
    except Exception:
        peak_gb = -1.0

    result = {
        'time_ms': float(np.mean(times) * 1000),
        'time_std_ms': float(np.std(times) * 1000),
        'time_median_ms': float(np.median(times) * 1000),
        'compile_ms': 0.0,
        'peak_mem_GB': float(peak_gb),
        'energy': e.numpy().tolist(),
    }
    if compute_force:
        result['forces'] = f.numpy().tolist()
    if compute_stress:
        result['stress'] = s.numpy().tolist()
    result['status'] = 'OK'
    return result


# ------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------
BACKEND_FN = {
    'pytorch': lambda sd, m, w, t: run_pytorch(sd, m, w, t),
    'tensorflow_eager': lambda sd, m, w, t: run_tensorflow_eager(sd, m, w, t),
    'tensorflow_tffunction': lambda sd, m, w, t: run_tensorflow_compiled(sd, m, w, t, jit_compile=False),
    'tensorflow_xla': lambda sd, m, w, t: run_tensorflow_compiled(sd, m, w, t, jit_compile=True),
    'savedmodel': lambda sd, m, w, t: run_savedmodel(sd, m, w, t),
}


def main():
    parser = argparse.ArgumentParser(description='XLA benchmark worker')
    parser.add_argument('backend', choices=list(BACKEND_FN.keys()))
    parser.add_argument('system_data_json_path', help='Path to temp JSON file with system data')
    parser.add_argument('mode', choices=['energy', 'energy_forces', 'energy_forces_stress'])
    parser.add_argument('warmup', type=int)
    parser.add_argument('timing_runs', type=int)
    args = parser.parse_args()

    system_data = _load_system_data(args.system_data_json_path)

    result = {
        'backend': args.backend,
        'mode': args.mode,
        'n_atoms': system_data['n_atoms'],
    }

    try:
        fn = BACKEND_FN[args.backend]
        worker_result = fn(system_data, args.mode, args.warmup, args.timing_runs)
        result.update(worker_result)
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = str(exc)[:500]
        traceback.print_exc(file=sys.stderr)

    print(json.dumps(result))


if __name__ == '__main__':
    main()
