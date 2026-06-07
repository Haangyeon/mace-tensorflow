#!/usr/bin/env python3
"""
Memory Scaling Benchmark Worker — runs in an isolated subprocess.

Usage:
    python _memory_worker.py <backend> <system_data_json_path> <mode>

Prints a single JSON line to stdout with memory & correctness results.
"""
import argparse
import json
import os
import sys
import time
import traceback

os.environ['TF_FORCE_GPU_ALLOW_GROWTH'] = 'true'

_this_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.join(_this_dir, '..')
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)
if _this_dir not in sys.path:
    sys.path.insert(0, _this_dir)

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON, REF_DIR

TOL_E_PER_ATOM = 1e-8
TOL_E_FLOOR = 1e-6
TOL_F = 1e-5
TOL_S = 1e-4


def e_threshold(n_atoms):
    return max(TOL_E_FLOOR, TOL_E_PER_ATOM * n_atoms)


def _load_system_data(json_path):
    with open(json_path, 'r') as f:
        return json.load(f)


def _prepare_cell(system_data):
    cell_np = system_data.get('cell')
    if cell_np is None:
        return None
    import numpy as np
    cell_arr = np.array(cell_np, dtype=np.float64)
    if cell_arr.ndim == 3 and cell_arr.shape[0] == 1:
        cell_arr = cell_arr[0]
    return cell_arr


# ------------------------------------------------------------------
# PyTorch backend
# ------------------------------------------------------------------
def run_pytorch(system_data, mode):
    import torch
    import numpy as np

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
    n_edges = system_data['n_edges']

    positions = torch.tensor(system_data['positions'], dtype=torch.float64, device='cuda')
    edge_index = torch.tensor(system_data['edge_index'], dtype=torch.long, device='cuda')
    node_attrs = torch.tensor(system_data['node_attrs'], dtype=torch.float64, device='cuda')
    batch = torch.zeros(n_atoms, dtype=torch.long, device='cuda')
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
        def __contains__(self, key): return key in self._dict
        def __getitem__(self, key): return self._dict[key]
        def __setitem__(self, key, val): self._dict[key] = val; setattr(self, key, val)
        def get(self, key, default=None): return self._dict.get(key, default)

    data = _Data(
        positions=positions, edge_index=edge_index, node_attrs=node_attrs,
        batch=batch, shifts=shifts, cell=cell, unit_shifts=unit_shifts,
        ptr=torch.tensor([0, n_atoms], dtype=torch.long, device='cuda'),
    )

    # Reset memory stats before run
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    try:
        if compute_force:
            data.positions = positions.clone().requires_grad_(True)
            out = model(data, compute_force=True, compute_stress=compute_stress)
        else:
            with torch.no_grad():
                out = model(data, compute_force=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        peak_allocated_gb = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1024**3

        result = {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'peak_allocated_gb': round(peak_allocated_gb, 4),
            'peak_reserved_gb': round(peak_reserved_gb, 4),
            'energy': out['energy'].detach().cpu().numpy().tolist(),
        }
        if compute_force:
            result['forces'] = out['forces'].detach().cpu().numpy().tolist()
        if compute_stress:
            result['stress'] = out['stress'].detach().cpu().numpy().tolist()
        return result
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {'status': 'OOM', 'error': 'CUDA OOM'}
    except RuntimeError as e:
        if 'out of memory' in str(e).lower() or 'OOM' in str(e):
            torch.cuda.empty_cache()
            return {'status': 'OOM', 'error': 'CUDA OOM'}
        raise


# ------------------------------------------------------------------
# TF eager backend
# ------------------------------------------------------------------
def run_tensorflow_eager(system_data, mode):
    import tensorflow as tf
    import numpy as np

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

    try:
        # Reset memory info by reading current baseline
        tf.config.experimental.reset_memory_stats('GPU:0')

        t0 = time.perf_counter()
        out = model(inputs, compute_force=compute_force, compute_stress=compute_stress,
                    forward_mode='inference')
        _ = out['energy'].numpy()  # force sync
        t1 = time.perf_counter()

        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', 0) / 1024**3

        result = {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'peak_allocated_gb': round(peak_gb, 4),
            'peak_reserved_gb': round(peak_gb, 4),  # TF doesn't easily separate
            'energy': out['energy'].numpy().tolist(),
        }
        if compute_force:
            result['forces'] = out['forces'].numpy().tolist()
        if compute_stress:
            result['stress'] = out['stress'].numpy().tolist()
        return result
    except tf.errors.ResourceExhaustedError:
        return {'status': 'OOM', 'error': 'TF ResourceExhausted (OOM)'}
    except Exception as e:
        err_str = str(e).lower()
        if 'out of memory' in err_str or 'resource exhausted' in err_str or 'oom' in err_str:
            return {'status': 'OOM', 'error': f'TF OOM: {str(e)[:200]}'}
        raise


# ------------------------------------------------------------------
# TF XLA backend
# ------------------------------------------------------------------
def run_tensorflow_xla(system_data, mode):
    import tensorflow as tf
    import numpy as np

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

    @tf.function(jit_compile=True)
    def xla_fn(inputs, compute_force, compute_stress):
        return model(inputs, compute_force=compute_force, compute_stress=compute_stress)

    try:
        # Compile + first run
        t_compile = time.perf_counter()
        out_warmup = xla_fn(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out_warmup['energy'].numpy()
        compile_ms = (time.perf_counter() - t_compile) * 1000

        # Reset memory stats after compile, then timed run
        tf.config.experimental.reset_memory_stats('GPU:0')

        t0 = time.perf_counter()
        out = xla_fn(inputs, compute_force=compute_force, compute_stress=compute_stress)
        _ = out['energy'].numpy()
        t1 = time.perf_counter()

        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', 0) / 1024**3

        result = {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'compile_ms': round(compile_ms, 1),
            'peak_allocated_gb': round(peak_gb, 4),
            'peak_reserved_gb': round(peak_gb, 4),
            'energy': out['energy'].numpy().tolist(),
        }
        if compute_force:
            result['forces'] = out['forces'].numpy().tolist()
        if compute_stress:
            result['stress'] = out['stress'].numpy().tolist()
        return result
    except tf.errors.ResourceExhaustedError:
        return {'status': 'OOM', 'error': 'TF XLA ResourceExhausted (OOM)'}
    except Exception as e:
        err_str = str(e).lower()
        msg = str(e)[:300]
        if 'out of memory' in err_str or 'resource exhausted' in err_str or 'oom' in err_str:
            return {'status': 'OOM', 'error': f'TF XLA OOM: {msg}'}
        # Check for unsupported ops (e.g., stress XLA issue)
        if 'unsupported' in err_str or 'cannot compile' in err_str:
            return {'status': 'ERROR', 'error': f'XLA compile error: {msg}'}
        raise


# ------------------------------------------------------------------
# SavedModel backend
# ------------------------------------------------------------------
def run_savedmodel(system_data, mode):
    import tensorflow as tf
    import numpy as np

    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint
    from tf_mace.saved_model import save_mace_model

    config = load_checkpoint_config()
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON)
    export_dir = os.path.join(REF_DIR, 'savedmodel_mem_bench')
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

    try:
        tf.config.experimental.reset_memory_stats('GPU:0')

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

        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', 0) / 1024**3

        result = {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'peak_allocated_gb': round(peak_gb, 4),
            'peak_reserved_gb': round(peak_gb, 4),
            'energy': e.numpy().tolist(),
        }
        if compute_force:
            result['forces'] = f.numpy().tolist()
        if compute_stress:
            result['stress'] = s.numpy().tolist()
        return result
    except tf.errors.ResourceExhaustedError:
        return {'status': 'OOM', 'error': 'SavedModel ResourceExhausted (OOM)'}
    except Exception as e:
        err_str = str(e).lower()
        if 'out of memory' in err_str or 'resource exhausted' in err_str or 'oom' in err_str:
            return {'status': 'OOM', 'error': f'SavedModel OOM: {str(e)[:200]}'}
        raise


# ------------------------------------------------------------------
# Dispatcher
# ------------------------------------------------------------------
BACKEND_FN = {
    'pytorch': lambda sd, m: run_pytorch(sd, m),
    'tensorflow_eager': lambda sd, m: run_tensorflow_eager(sd, m),
    'tensorflow_xla': lambda sd, m: run_tensorflow_xla(sd, m),
    'savedmodel': lambda sd, m: run_savedmodel(sd, m),
}


def main():
    parser = argparse.ArgumentParser(description='Memory scaling benchmark worker')
    parser.add_argument('backend', choices=list(BACKEND_FN.keys()))
    parser.add_argument('system_data_json_path')
    parser.add_argument('mode', choices=['energy', 'energy_forces', 'energy_forces_stress'])
    args = parser.parse_args()

    system_data = _load_system_data(args.system_data_json_path)

    result = {
        'backend': args.backend,
        'mode': args.mode,
        'n_atoms': system_data['n_atoms'],
        'n_edges': system_data['n_edges'],
        'pbc': system_data.get('pbc', False),
    }

    try:
        fn = BACKEND_FN[args.backend]
        worker_result = fn(system_data, args.mode)
        result.update(worker_result)
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = str(exc)[:500]
        traceback.print_exc(file=sys.stderr)

    print(json.dumps(result))


if __name__ == '__main__':
    main()
