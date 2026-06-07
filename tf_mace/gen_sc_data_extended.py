"""
Generate Extended SymmetricContraction Reference Data
=====================================================

Tests multiple configurations approaching real MACE usage:
- Multiple irreps_in sizes
- correlation = 2, 3
- Output irreps: 0e, 1o, 2e
- element_dependent: True/False (num_elements=1 vs 4)
- Various batch sizes

Run with: conda run -n mace python tf_mace/gen_sc_data_extended.py
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if '' in sys.path:
    sys.path.remove('')
if '.' in sys.path:
    sys.path.remove('.')

import torch
_ol = torch.load
def _pl(f, *a, **kw):
    if 'weights_only' not in kw:
        kw['weights_only'] = False
    return _ol(f, *a, **kw)
torch.load = _pl

from e3nn import o3
from mace.modules.symmetric_contraction import SymmetricContraction

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUT_DIR, exist_ok=True)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")

torch.set_default_dtype(torch.float64)

# Test configurations
CONFIGS = [
    # (name, irreps_in, irreps_out, correlation, num_elements, batch)
    ("small_corr2",     "1x0e+1x1o",           "1x0e",       2, 2, 5),
    ("small_corr3",     "1x0e+1x1o",           "1x0e",       3, 2, 5),
    ("med4_corr2",      "4x0e+4x1o+4x2e",      "4x0e",       2, 2, 7),
    ("med4_corr3",      "4x0e+4x1o+4x2e",      "4x0e",       3, 2, 7),
    ("med8_corr2",      "8x0e+8x1o+8x2e",      "8x0e",       2, 4, 7),
    ("med8_corr3",      "8x0e+8x1o+8x2e",      "8x0e",       3, 4, 7),
    ("med16_corr2",     "16x0e+16x1o+16x2e",   "16x0e",      2, 2, 5),
    ("med16_corr3",     "16x0e+16x1o+16x2e",   "16x0e",      3, 2, 5),
    # Non-scalar output
    ("med4_1o_corr2",   "4x0e+4x1o+4x2e",      "4x1o",       2, 2, 7),
    ("med4_2e_corr2",   "4x0e+4x1o+4x2e",      "4x2e",       2, 2, 7),
    ("med4_1o_corr3",   "4x0e+4x1o+4x2e",      "4x1o",       3, 2, 7),
    # Multi-output irreps
    ("med4_multi_corr2","4x0e+4x1o+4x2e",      "4x0e+4x1o",  2, 2, 7),
    ("med4_multi_corr3","4x0e+4x1o+4x2e",      "4x0e+4x1o",  3, 2, 7),
    # No element dependence (num_elements=1)
    ("med4_no_elem",    "4x0e+4x1o+4x2e",      "4x0e",       2, 1, 7),
    # Large batch
    ("med4_large_batch","4x0e+4x1o+4x2e",      "4x0e",       2, 2, 23),
]


def gen_one_config(name, irreps_in_str, irreps_out_str, correlation, num_elements, batch):
    print(f"\n--- {name} ---")
    print(f"  irreps_in={irreps_in_str}, irreps_out={irreps_out_str}")
    print(f"  corr={correlation}, num_elem={num_elements}, batch={batch}")

    irreps_in = o3.Irreps(irreps_in_str)
    irreps_out = o3.Irreps(irreps_out_str)

    torch.manual_seed(SEED)
    np.random.seed(SEED)

    sc = SymmetricContraction(
        irreps_in=irreps_in,
        irreps_out=irreps_out,
        correlation=correlation,
        irrep_normalization="component",
        num_elements=num_elements,
    ).double().to(DEVICE)

    # Generate input
    # MACE's SymmetricContraction expects x with shape:
    #   (batch, num_features, coupling_irreps.dim)
    # where coupling_irreps = irreps without multiplicities
    # e.g., for 4x0e+4x1o+4x2e: coupling_irreps = 0e+1o+2e, dim=9
    num_features = sc.contractions[0].num_features
    coupling_irreps = sc.contractions[0].coupling_irreps
    coupling_dim = coupling_irreps.dim
    x_input = torch.randn(batch, num_features, coupling_dim, dtype=torch.float64, device=DEVICE)
    y_input = torch.zeros(batch, num_elements, dtype=torch.float64, device=DEVICE)
    if num_elements > 1:
        y_indices = torch.randint(0, num_elements, (batch,), device=DEVICE)
        y_input.scatter_(1, y_indices.unsqueeze(1), 1.0)
    else:
        y_input[:, 0] = 1.0

    with torch.no_grad():
        output = sc(x_input, y_input)

    # Extract per-contraction data
    contractions_data = []
    for c_idx, contr in enumerate(sc.contractions):
        c_data = {}

        # U_matrices
        for nu in range(1, correlation + 1):
            U = contr.U_tensors(nu)
            c_data[f'U_nu{nu}'] = U.cpu().numpy()

        # Weights
        c_data['weights_max'] = contr.weights_max.data.cpu().numpy()
        for i, w in enumerate(contr.weights):
            c_data[f'weights_{i}'] = w.data.cpu().numpy()

        # weights_zeroed flags
        for nu in range(1, correlation + 1):
            if nu == correlation:
                buf_name = "weights_max_zeroed"
            else:
                buf_name = f"weights_{nu - 1}_zeroed"
            if buf_name in dict(contr.named_buffers()):
                c_data[f'w_zeroed_nu{nu}'] = dict(contr.named_buffers())[buf_name].cpu().numpy()

        contractions_data.append(c_data)

    print(f"  output shape: {tuple(output.shape)}")

    # Save
    data = {
        'x_input': x_input.cpu().numpy(),
        'y_input': y_input.cpu().numpy(),
        'output': output.cpu().numpy(),
        'irreps_in_str': np.array(irreps_in_str),
        'irreps_out_str': np.array(irreps_out_str),
        'coupling_irreps_str': np.array(str(coupling_irreps)),
        'correlation': np.array(correlation),
        'num_elements': np.array(num_elements),
        'num_features': np.array(num_features),
        'coupling_dim': np.array(coupling_dim),
        'n_contractions': np.array(len(sc.contractions)),
    }

    for c_idx, c_data in enumerate(contractions_data):
        prefix = f'c{c_idx}_' if len(contractions_data) > 1 else ''
        for key, val in c_data.items():
            data[f'{prefix}{key}'] = val

    out_path = os.path.join(OUT_DIR, f'sc_ext_{name}.npz')
    np.savez_compressed(out_path, **data)
    print(f"  Saved: {out_path}")
    return name


def main():
    print("=" * 60)
    print(" Extended SymmetricContraction Reference Data")
    print("=" * 60)

    results = []
    for cfg in CONFIGS:
        try:
            name = gen_one_config(*cfg)
            results.append((name, "OK"))
        except Exception as e:
            print(f"  FAILED: {e}")
            results.append((cfg[0], f"FAIL: {e}"))

    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    for name, status in results:
        print(f"  [{status}] {name}")
    print(f"\n Done! {sum(1 for _, s in results if s == 'OK')}/{len(results)} succeeded.")


if __name__ == "__main__":
    main()
