"""
Extended SymmetricContraction Alignment Tests
==============================================

Tests multiple configurations approaching real MACE usage.

Usage:
    1. Generate PT reference data (in mace env):
       conda run -n mace python tf_mace/gen_sc_data_extended.py
    2. Run TF alignment (in TraeAI-2 env):
       python tf_mace/test_sc_extended.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

TOLERANCE = 1e-7
REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

# All test configurations (must match gen_sc_data_extended.py)
CONFIGS = [
    "small_corr2",
    "small_corr3",
    "med4_corr2",
    "med4_corr3",
    "med8_corr2",
    "med8_corr3",
    "med16_corr2",
    "med16_corr3",
    "med4_1o_corr2",
    "med4_2e_corr2",
    "med4_1o_corr3",
    "med4_multi_corr2",
    "med4_multi_corr3",
    "med4_no_elem",
    "med4_large_batch",
]


def decode_str(s):
    if isinstance(s, bytes):
        return s.decode('utf-8')
    return str(s)


def test_one_config(name):
    """Run alignment test for one SC configuration."""
    import tensorflow as tf
    from tf_mace.symmetric_contraction import SymmetricContraction

    path = os.path.join(REF_DIR, f'sc_ext_{name}.npz')
    if not os.path.exists(path):
        print(f"  SKIP: {path} not found")
        return None

    data = np.load(path, allow_pickle=True)

    x = data['x_input']
    y = data['y_input']
    y_pt = data['output']
    irreps_in_str = decode_str(data['irreps_in_str'])
    irreps_out_str = decode_str(data['irreps_out_str'])
    correlation = int(data['correlation'])
    num_elements = int(data['num_elements'])
    n_contr = int(data['n_contractions'])

    # Create TF SC
    tf_sc = SymmetricContraction(
        irreps_in=irreps_in_str,
        irreps_out=irreps_out_str,
        correlation=correlation,
        num_elements=num_elements,
        dtype=tf.float64
    )

    # Set U_matrices and weights for each contraction
    for c_idx in range(n_contr):
        prefix = f'c{c_idx}_' if n_contr > 1 else ''
        contr = tf_sc.contractions[c_idx]

        # U_matrices
        for nu in range(1, correlation + 1):
            U_key = f'{prefix}U_nu{nu}'
            if U_key in data:
                contr.set_U_matrix(nu, data[U_key])

        # Weights
        wmax_key = f'{prefix}weights_max'
        if wmax_key in data:
            weights_max = data[wmax_key]
            weights_list = []
            i = 0
            while True:
                w_key = f'{prefix}weights_{i}'
                if w_key in data:
                    weights_list.append(data[w_key])
                    i += 1
                else:
                    break
            contr.set_weights_from_numpy(weights_max, weights_list)

    # Run
    y_tf = tf_sc(tf.constant(x, dtype=tf.float64), tf.constant(y, dtype=tf.float64)).numpy()

    if y_pt.shape != y_tf.shape:
        print(f"  [FAIL] {name}: shape PT={y_pt.shape} vs TF={y_tf.shape}")
        data.close()
        return False

    err = float(np.max(np.abs(y_pt - y_tf)))
    status = "OK" if err < TOLERANCE else "FAIL"
    print(f"  [{status}] {name}: max_err={err:.2e}, shape={y_pt.shape}")

    if err >= TOLERANCE:
        # Show worst samples
        per_sample_err = np.max(np.abs(y_pt - y_tf), axis=-1)
        worst_idx = np.argsort(per_sample_err)[-3:]
        for idx in worst_idx:
            print(f"    sample {idx}: err={per_sample_err[idx]:.2e}")

    data.close()
    return err < TOLERANCE


def main():
    print("=" * 60)
    print(" Extended SC Alignment Tests")
    print("=" * 60)
    print(f" Tolerance: {TOLERANCE:.0e}")

    try:
        import tensorflow as tf
        print(f" TensorFlow: {tf.__version__}")
    except ImportError:
        print(" ERROR: TensorFlow not available!")
        return False

    results = {}
    for name in CONFIGS:
        try:
            passed = test_one_config(name)
            results[name] = passed
        except Exception as e:
            print(f"  [FAIL] {name}: EXCEPTION - {e}")
            import traceback
            traceback.print_exc()
            results[name] = False

    # Summary
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    passed = sum(1 for v in results.values() if v is True)
    skipped = sum(1 for v in results.values() if v is None)
    failed = sum(1 for v in results.values() if v is False)
    total = len(results)

    for name, ok in results.items():
        if ok is None:
            mark = "SKIP"
        elif ok:
            mark = "PASS"
        else:
            mark = "FAIL"
        print(f"  [{mark}] {name}")

    print(f"\n Total: {total}, Passed: {passed}, Failed: {failed}, Skipped: {skipped}")

    if passed + failed > 0 and failed == 0:
        print("\n All SC configurations numerically aligned!")
    elif failed > 0:
        print(f"\n {failed} configuration(s) FAILED!")

    return failed == 0


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
