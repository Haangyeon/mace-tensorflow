#!/usr/bin/env python3
"""
Low-rank TP Memory Benchmark Worker — isolated subprocess.

Usage:
    python _lowrank_worker.py <rank> <system_json> <mode>

rank: 4, 8, 16, 32, full
mode: energy, energy_forces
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


def run_lowrank_xla(system_data, mode, rank_str):
    import tensorflow as tf
    import numpy as np

    gpus = tf.config.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

    from tf_mace.converter import convert_checkpoint

    config = load_checkpoint_config()
    rank = None if rank_str == 'full' else int(rank_str)
    model = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON, dtype=tf.float64,
                               tp_rank=rank)

    compute_force = mode == 'energy_forces'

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

    # Also build full-rank model for correctness comparison
    model_full = convert_checkpoint(CKPT_NPZ, config_path=CKPT_JSON, dtype=tf.float64,
                                    tp_rank=None)

    @tf.function(jit_compile=True)
    def xla_fn(inputs, compute_force):
        return model(inputs, compute_force=compute_force, compute_stress=False,
                     forward_mode='inference')

    @tf.function(jit_compile=True)
    def xla_fn_full(inputs, compute_force):
        return model_full(inputs, compute_force=compute_force, compute_stress=False,
                          forward_mode='inference')

    try:
        # Compile + warmup
        t_compile = time.perf_counter()
        out_warmup = xla_fn(inputs, compute_force)
        _ = out_warmup['energy'].numpy()
        if compute_force:
            _ = out_warmup['forces'].numpy()
        compile_ms = (time.perf_counter() - t_compile) * 1000

        # Full-rank reference (for correctness)
        out_full = xla_fn_full(inputs, compute_force)
        _ = out_full['energy'].numpy()

        # Timed run
        tf.config.experimental.reset_memory_stats('GPU:0')

        t0 = time.perf_counter()
        out = xla_fn(inputs, compute_force)
        _ = out['energy'].numpy()
        if compute_force:
            _ = out['forces'].numpy()
        t1 = time.perf_counter()

        mem_info = tf.config.experimental.get_memory_info('GPU:0')
        peak_gb = mem_info.get('peak', 0) / 1024**3

        e_err = float(tf.reduce_max(tf.abs(out['energy'] - out_full['energy'])).numpy())

        result = {
            'status': 'OK',
            'time_ms': float((t1 - t0) * 1000),
            'compile_ms': round(compile_ms, 1),
            'peak_allocated_gb': round(peak_gb, 4),
            'peak_reserved_gb': round(peak_gb, 4),
            'energy': out['energy'].numpy().tolist(),
            'e_err': e_err,
        }

        if compute_force:
            f_err = float(tf.reduce_max(tf.abs(out['forces'] - out_full['forces'])).numpy())
            result['forces'] = out['forces'].numpy().tolist()
            result['f_err'] = f_err

        return result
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


def main():
    parser = argparse.ArgumentParser(description='Low-rank TP memory benchmark worker')
    parser.add_argument('rank', choices=['4', '8', '16', '32', 'full'])
    parser.add_argument('system_data_json_path')
    parser.add_argument('mode', choices=['energy', 'energy_forces'])
    args = parser.parse_args()

    with open(args.system_data_json_path, 'r') as f:
        system_data = json.load(f)

    result = {
        'rank': args.rank,
        'mode': args.mode,
        'n_atoms': system_data['n_atoms'],
        'n_edges': system_data['n_edges'],
    }

    try:
        worker_result = run_lowrank_xla(system_data, args.mode, args.rank)
        result.update(worker_result)
    except Exception as exc:
        result['status'] = 'ERROR'
        result['error'] = str(exc)[:500]
        traceback.print_exc(file=sys.stderr)

    print(json.dumps(result))


if __name__ == '__main__':
    main()
