#!/usr/bin/env python3
"""
Force Memory Optimization Worker — isolated subprocess.

Usage:
    python _force_worker.py <backend> <recompute> <dtype> <system_json> <mode>

backend:    pytorch, tensorflow_xla
recompute:  True, False
dtype:      float64
mode:       energy_forces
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

from benchmark import load_checkpoint_config, CKPT_NPZ, CKPT_JSON


def _prepare_cell(system_data):
    cell_np = system_data.get('cell')
    if cell_np is None:
        return None
    import numpy as np
    cell_arr = np.array(cell_np, dtype=np.float64)
    if cell_arr.ndim == 3 and cell_arr.shape[0] == 1:
        cell_arr = cell_arr[0]
    return cell_arr


def run_pytorch(system_data, mode, recompute_str):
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

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

    t0 = time.perf_counter()
    try:
        data.positions = positions.clone().requires_grad_(True)
        out = model(data, compute_force=True, compute_stress=False)
        torch.cuda.synchronize()
        t1 = time.perf_counter()

        peak_allocated_gb = torch.cuda.max_memory_allocated() / 1024**3
        peak_reserved_gb = torch.cuda.max_memory_reserved() / 1024**3

        return {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'peak_allocated_gb': round(peak_allocated_gb, 4),
            'peak_reserved_gb': round(peak_reserved_gb, 4),
            'energy': out['energy'].detach().cpu().numpy().tolist(),
            'forces': out['forces'].detach().cpu().numpy().tolist(),
        }
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        return {'status': 'OOM', 'error': 'CUDA OOM'}
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            torch.cuda.empty_cache()
            return {'status': 'OOM', 'error': 'CUDA OOM'}
        raise


def run_tensorflow_xla(system_data, mode, recompute_str, dtype_str, force_chunk_size=0):
    import tensorflow as tf
    import numpy as np

    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    recompute = recompute_str == 'True'
    tf_dtype = tf.float32 if dtype_str == 'float32' else tf.float64
    chunk_size = force_chunk_size if force_chunk_size > 0 else None
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON, dtype=tf_dtype,
                               recompute=recompute, force_chunk_size=chunk_size)

    inputs = {
        'positions': tf.constant(system_data['positions'], dtype=tf_dtype),
        'edge_index': tf.constant(system_data['edge_index'], dtype=tf.int32),
        'node_attrs': tf.constant(system_data['node_attrs'], dtype=tf_dtype),
        'batch': tf.constant(system_data['batch'], dtype=tf.int32),
        'shifts': tf.constant(system_data['unit_shifts'], dtype=tf_dtype),
    }
    cell_arr = _prepare_cell(system_data)
    if cell_arr is not None:
        inputs['cell'] = tf.constant(cell_arr, dtype=tf_dtype)

    # For force_chunk_size: use eager mode (not XLA) since chunking
    # requires multiple GradientTape calls which XLA can't compile
    if chunk_size is not None:
        # Eager mode with chunking
        try:
            tf.config.experimental.reset_memory_stats('GPU:0')
            t0 = time.perf_counter()
            out = model(inputs, compute_force=True, compute_stress=False,
                        forward_mode='inference')
            _ = out['energy'].numpy()
            _ = out['forces'].numpy()
            t1 = time.perf_counter()

            mem_info = tf.config.experimental.get_memory_info('GPU:0')
            peak_gb = mem_info.get('peak', 0) / 1024**3

            return {
                'status': 'OK',
                'time_ms': float((t1 - t0) * 1000),
                'compile_ms': 0,
                'peak_allocated_gb': round(peak_gb, 4),
                'peak_reserved_gb': round(peak_gb, 4),
                'energy': out['energy'].numpy().tolist(),
                'forces': out['forces'].numpy().tolist(),
            }
        except tf.errors.ResourceExhaustedError:
            return {'status': 'OOM', 'error': 'TF eager ResourceExhausted (OOM)'}
        except Exception as e:
            err_str = str(e).lower()
            if 'out of memory' in err_str or 'resource exhausted' in err_str:
                return {'status': 'OOM', 'error': f'TF eager OOM: {str(e)[:200]}'}
            raise

    else:
        # XLA mode (no chunking)
        @tf.function(jit_compile=True)
        def xla_fn(inputs):
            return model(inputs, compute_force=True, compute_stress=False,
                         forward_mode='inference')

        try:
            t_compile = time.perf_counter()
            out_warmup = xla_fn(inputs)
            _ = out_warmup['energy'].numpy()
            _ = out_warmup['forces'].numpy()
            compile_ms = (time.perf_counter() - t_compile) * 1000

            tf.config.experimental.reset_memory_stats('GPU:0')

            t0 = time.perf_counter()
            out = xla_fn(inputs)
            _ = out['energy'].numpy()
            _ = out['forces'].numpy()
            t1 = time.perf_counter()

            mem_info = tf.config.experimental.get_memory_info('GPU:0')
            peak_gb = mem_info.get('peak', 0) / 1024**3

            return {
                'status': 'OK',
                'time_ms': float((t1 - t0) * 1000),
                'compile_ms': round(compile_ms, 1),
                'peak_allocated_gb': round(peak_gb, 4),
                'peak_reserved_gb': round(peak_gb, 4),
                'energy': out['energy'].numpy().tolist(),
                'forces': out['forces'].numpy().tolist(),
            }
        except tf.errors.ResourceExhaustedError:
            return {'status': 'OOM', 'error': 'TF XLA ResourceExhausted (OOM)'}
        except Exception as e:
            err_str = str(e).lower()
            msg = str(e)[:300]
            if 'out of memory' in err_str or 'resource exhausted' in err_str:
                return {'status': 'OOM', 'error': f'TF XLA OOM: {msg}'}
            if 'unsupported' in err_str or 'cannot compile' in err_str:
                return {'status': 'ERROR', 'error': f'XLA compile error: {msg}'}
            raise


BACKEND_FN = {
    'pytorch': lambda sd, m, rec, dt, cs=0: run_pytorch(sd, m, rec),
    'tensorflow_xla': lambda sd, m, rec, dt, cs=0: run_tensorflow_xla(sd, m, rec, dt, cs),
}


def main():
    parser = argparse.ArgumentParser(description='Force memory benchmark worker')
    parser.add_argument('backend', choices=list(BACKEND_FN.keys()))
    parser.add_argument('recompute', choices=['True', 'False'])
    parser.add_argument('dtype', choices=['float64'])
    parser.add_argument('system_data_json_path')
    parser.add_argument('mode', choices=['energy_forces'])
    parser.add_argument('--force-chunk-size', type=int, default=0,
                        help='Force chunk size (0 = no chunking)')
    args = parser.parse_args()

    with open(args.system_data_json_path, 'r') as f:
        system_data = json.load(f)

    result = {
        'backend': args.backend,
        'recompute': args.recompute == 'True',
        'dtype': args.dtype,
        'mode': args.mode,
        'n_atoms': system_data['n_atoms'],
        'n_edges': system_data['n_edges'],
    }

    try:
        fn = BACKEND_FN[args.backend]
        worker_result = fn(system_data, args.mode, args.recompute, args.dtype,
                           args.force_chunk_size)
        result.update(worker_result)
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = str(exc)[:500]
        traceback.print_exc(file=sys.stderr)

    print(json.dumps(result))


if __name__ == '__main__':
    main()
