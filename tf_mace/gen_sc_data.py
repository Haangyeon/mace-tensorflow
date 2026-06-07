"""
Generate PyTorch-MACE SymmetricContraction Reference Data
==========================================================

Run with: D:\conda_envs\mace\python.exe tf_mace/gen_sc_data.py

Saves reference data (inputs, weights, U_matrices, outputs) to tf_mace/ref_data/sc.npz
"""

import sys
import os
import numpy as np

# Ensure we use the installed MACE package, not local one
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Remove current directory from path to avoid local mace conflict
if '' in sys.path:
    sys.path.remove('')
if '.' in sys.path:
    sys.path.remove('.')

# Fix PyTorch 2.6+ weights_only issue - MUST be at the top before any torch usage
import torch
_ol = torch.load
def _pl(f, *a, **kw):
    if 'weights_only' not in kw:
        kw['weights_only'] = False
    return _ol(f, *a, **kw)
torch.load = _pl

import torch
from e3nn import o3
from mace.modules.symmetric_contraction import SymmetricContraction

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUT_DIR, exist_ok=True)

# GPU Setup
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Use float64
torch.set_default_dtype(torch.float64)


def main():
    print("=" * 60)
    print(" Generate SymmetricContraction Reference Data")
    print("=" * 60)

    # ---- Configuration ----
    irreps_in = o3.Irreps("0e + 1o")    # dim=4 (1+3)
    irreps_out = o3.Irreps("0e")         # dim=1
    correlation = 2
    num_elements = 2
    irrep_normalization = "component"

    print(f"  irreps_in  = {irreps_in} (dim={irreps_in.dim})")
    print(f"  irreps_out = {irreps_out} (dim={irreps_out.dim})")
    print(f"  correlation = {correlation}")
    print(f"  num_elements = {num_elements}")
    print(f"  irrep_normalization = {irrep_normalization}")

    # ---- Create SymmetricContraction ----
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    sc = SymmetricContraction(
        irreps_in=irreps_in,
        irreps_out=irreps_out,
        correlation=correlation,
        irrep_normalization=irrep_normalization,
        num_elements=num_elements,
    ).double().to(DEVICE)

    # ---- Extract internal structure ----
    # sc.contractions is a ModuleList with one Contraction per output irrep
    # Since irreps_out = "0e" has only one irrep, there is exactly 1 contraction
    assert len(sc.contractions) == 1, f"Expected 1 contraction, got {len(sc.contractions)}"
    contr = sc.contractions[0]

    num_features = contr.num_features  # scalar channel count
    coupling_irreps = contr.coupling_irreps  # irreps without multiplicities

    print(f"  num_features (scalar channels) = {num_features}")
    print(f"  coupling_irreps = {coupling_irreps}")

    # ---- Generate input data ----
    batch = 5

    # x_input: (batch, num_features, coupling_dim) = (5, 1, 4)
    x_input = torch.randn(batch, num_features, irreps_in.dim, dtype=torch.float64, device=DEVICE)
    # y_input: (batch, num_elements) = (5, 2) - element encoding (one-hot)
    y_input = torch.zeros(batch, num_elements, dtype=torch.float64, device=DEVICE)
    y_indices = torch.randint(0, num_elements, (batch,), device=DEVICE)
    y_input.scatter_(1, y_indices.unsqueeze(1), 1.0)

    print(f"  x_input shape: {tuple(x_input.shape)}")
    print(f"  y_input shape: {tuple(y_input.shape)}")

    # ---- Run forward pass ----
    with torch.no_grad():
        output = sc(x_input, y_input)

    print(f"  output shape: {tuple(output.shape)}")

    # ---- Extract U_matrices ----
    U_matrices = {}
    for nu in range(1, correlation + 1):
        U = contr.U_tensors(nu)
        U_matrices[f'U_matrix_nu{nu}'] = U.cpu().numpy()
        print(f"  U_matrix_nu{nu} shape: {tuple(U.shape)}")

    # ---- Extract weights ----
    # weights_max: the weight for the highest correlation order
    weights_max = contr.weights_max.data.cpu().numpy()
    print(f"  weights_max shape: {tuple(weights_max.shape)}")

    # weights: ParameterList of weights for lower orders (correlation-1 .. 1)
    weights_i = {}
    for i, w in enumerate(contr.weights):
        key = f'weights_{i}'
        weights_i[key] = w.data.cpu().numpy()
        print(f"  weights[{i}] ({key}) shape: {tuple(w.shape)}")

    # ---- Extract weights_X_zeroed flags ----
    weights_zeroed = {}
    for nu in range(1, correlation + 1):
        if nu == correlation:
            buf_name = "weights_max_zeroed"
        else:
            buf_name = f"weights_{nu - 1}_zeroed"
        if buf_name in dict(contr.named_buffers()):
            flag = dict(contr.named_buffers())[buf_name].cpu().numpy()
            weights_zeroed[f'weights_nu{nu}_zeroed'] = flag
            print(f"  {buf_name} = {flag}")

    # ---- Extract einsum patterns ----
    # The main graph (highest correlation order)
    # For lower orders: contractions_weighting and contractions_features
    einsum_patterns = {}

    # The main pattern for correlation=2 (highest order)
    # parse_subscript_main for i=correlation=2, irrep_out.lmax=0:
    #   ALPHABET[0..0] + "ik,ekc,bci,be -> bc" + ALPHABET[0..0]
    #   = "wik,ekc,bci,be -> bcw"
    # But since irrep_out.lmax=0, min(irrep_out.lmax,1)=0, so:
    #   range(2+0-1) = range(1) -> ALPHABET[0] = "w"
    #   "wik,ekc,bci,be -> bcw"
    # Actually let's just reconstruct the pattern strings from the code logic
    ALPHABET = ["w", "x", "v", "n", "z", "r", "t", "y", "u", "o", "p", "s"]

    irrep_out_lmax = irreps_out.lmax  # 0

    # Main pattern (i = correlation)
    i = correlation
    main_lhs = "".join([ALPHABET[j] for j in range(i + min(irrep_out_lmax, 1) - 1)])
    main_rhs = "".join([ALPHABET[j] for j in range(i + min(irrep_out_lmax, 1) - 1)])
    main_pattern = f"{main_lhs}ik,ekc,bci,be -> bc{main_rhs}"
    einsum_patterns['main'] = main_pattern
    print(f"  einsum main pattern: {main_pattern}")

    # Lower order patterns
    for idx in range(len(contr.contractions_weighting)):
        # i goes from correlation-1 down to 1
        i_lower = correlation - idx - 1
        # weighting pattern
        w_lhs = "".join([ALPHABET[j] for j in range(i_lower + min(irrep_out_lmax, 1))])
        w_rhs = "".join([ALPHABET[j] for j in range(i_lower + min(irrep_out_lmax, 1))])
        weighting_pattern = f"{w_lhs}k,ekc,be->bc{w_rhs}"
        einsum_patterns[f'weighting_{i_lower}'] = weighting_pattern
        print(f"  einsum weighting_{i_lower} pattern: {weighting_pattern}")

        # features pattern
        f_lhs = "".join([ALPHABET[j] for j in range(i_lower - 1 + min(irrep_out_lmax, 1))])
        f_rhs = "".join([ALPHABET[j] for j in range(i_lower - 1 + min(irrep_out_lmax, 1))])
        features_pattern = f"bc{f_lhs}i,bci->bc{f_rhs}"
        einsum_patterns[f'features_{i_lower}'] = features_pattern
        print(f"  einsum features_{i_lower} pattern: {features_pattern}")

    # ---- Save everything ----
    data = {
        'x_input': x_input.cpu().numpy(),
        'y_input': y_input.cpu().numpy(),
        'output': output.cpu().numpy(),
        'irreps_in_str': str(irreps_in),
        'irreps_out_str': str(irreps_out),
        'correlation': np.array(correlation),
        'num_elements': np.array(num_elements),
        'num_features': np.array(num_features),
        'coupling_irreps_str': str(coupling_irreps),
        'weights_max': weights_max,
    }

    # Add U_matrices
    for key, val in U_matrices.items():
        data[key] = val

    # Add weights_i
    for key, val in weights_i.items():
        data[key] = val

    # Add weights_zeroed flags
    for key, val in weights_zeroed.items():
        data[key] = val

    # Add einsum patterns as string arrays
    for key, val in einsum_patterns.items():
        data[f'einsum_{key}'] = np.array(val)

    out_path = os.path.join(OUT_DIR, 'sc.npz')
    np.savez_compressed(out_path, **data)
    print(f"\n  Saved: {out_path}")

    # ---- Verification: print summary ----
    print("\n" + "=" * 60)
    print(" Summary")
    print("=" * 60)
    print(f"  irreps_in:  {irreps_in} (dim={irreps_in.dim})")
    print(f"  irreps_out: {irreps_out} (dim={irreps_out.dim})")
    print(f"  coupling_irreps: {coupling_irreps}")
    print(f"  num_features: {num_features}")
    print(f"  correlation: {correlation}")
    print(f"  num_elements: {num_elements}")
    print(f"  x_input shape: {tuple(x_input.shape)}")
    print(f"  y_input shape: {tuple(y_input.shape)}")
    print(f"  output shape: {tuple(output.shape)}")
    for nu in range(1, correlation + 1):
        U = contr.U_tensors(nu)
        print(f"  U_matrix_nu{nu} shape: {tuple(U.shape)}")
    print(f"  weights_max shape: {tuple(weights_max.shape)}")
    for key, val in weights_i.items():
        print(f"  {key} shape: {tuple(val.shape)}")
    for key, val in weights_zeroed.items():
        print(f"  {key}: {val}")
    for key, val in einsum_patterns.items():
        print(f"  einsum_{key}: {val}")
    print("=" * 60)
    print(" Done!")


if __name__ == "__main__":
    main()
