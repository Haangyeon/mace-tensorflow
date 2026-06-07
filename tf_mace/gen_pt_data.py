"""
Generate PyTorch-MACE Reference Data for Alignment Testing
==========================================================

Run with: D:\conda_envs\mace\python.exe tf_mace/gen_pt_data.py

Saves reference data (inputs, weights, outputs) to tf_mace/ref_data/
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

# Fix PyTorch 2.6+ weights_only issue
import torch
_original_torch_load = torch.load
def _patched_load(f, *args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _original_torch_load(f, *args, **kwargs)
torch.load = _patched_load

import torch
from e3nn import o3
from mace.modules.blocks import LinearReadoutBlock as PT_Readout

SEED = 42
OUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data')
os.makedirs(OUT_DIR, exist_ok=True)

# GPU Setup - Use GPU if available to avoid CPU load
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {DEVICE}")
if DEVICE.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")


def save(name, **data):
    path = os.path.join(OUT_DIR, f'{name}.npz')
    np.savez_compressed(path, **data)
    print(f"  Saved: {path}")


def gen_irreps():
    """Save Irreps parsing reference data."""
    print("\n[PT] Generating Irreps data...")
    test_cases = [
        "1x0e",
        "2x1o",
        "4x0e + 2x1o",
        "16x0e + 16x1o + 16x2e",
        "32x0e + 32x1o",
        "128x0e + 128x1o + 128x2e",
    ]
    dims = []
    lens = []
    slices_list = []
    for s in test_cases:
        ir = o3.Irreps(s)
        dims.append(ir.dim)
        lens.append(len(ir))
        sl = [(st.start, st.stop) for st in ir.slices()]
        slices_list.append(sl)

    save('irreps',
         cases=np.array(test_cases),
         dims=np.array(dims),
         lens=np.array(lens))
    # Save slices separately as they're variable-length
    import json
    with open(os.path.join(OUT_DIR, 'irreps_slices.json'), 'w') as f:
        json.dump(slices_list, f)


def gen_spherical_harmonics():
    """Save SH Y_lm reference data."""
    print("\n[PT] Generating Spherical Harmonics data...")
    np.random.seed(SEED)
    n_samples = 50
    directions = np.random.randn(n_samples, 3).astype(np.float64)
    norms = np.linalg.norm(directions, axis=1, keepdims=True)
    directions = directions / norms

    results = {'directions': directions}
    for l in range(3):  # l=0,1,2
        sh = o3.SphericalHarmonics([l], normalize=False, normalization='component')
        sh = sh.to(DEVICE)  # Move model to GPU
        y = sh(torch.from_numpy(directions).double().to(DEVICE)).cpu().detach().numpy()
        results[f'y_l{l}'] = y

    save('sh', **results)


def gen_cg_coefficients():
    """Save CG coefficient reference data.

    We save wigner_3j directly, which is what e3nn FullTensorProduct uses
    internally for coupling real spherical harmonics.
    """
    print("\n[PT] Generating CG Coefficients data...")
    from e3nn.o3._wigner import wigner_3j

    # Generate all valid (l1, l2, L) triplets for l1, l2 up to max_ell
    max_ell = 5  # generous upper bound for future use
    pairs = []
    for l1 in range(max_ell + 1):
        for l2 in range(max_ell + 1):
            for L in range(abs(l1 - l2), l1 + l2 + 1):
                pairs.append((l1, l2, L))

    cg_data = {}
    for l1, l2, L in pairs:
        # Force float64: e3nn's wigner_3j returns float32 by default
        w3j = wigner_3j(l1, l2, L).double().numpy().astype(np.float64)
        key = f'cg_{l1}_{l2}_{L}'
        cg_data[key] = w3j

    save('cg', **cg_data,
         pairs_l1=np.array([p[0] for p in pairs]),
         pairs_l2=np.array([p[1] for p in pairs]),
         pairs_L=np.array([p[2] for p in pairs]))


def gen_equivariant_linear():
    """Save Equivariant Linear reference data using e3nn.o3.Linear.

    Uses e3nn's actual Linear layer so that the flat weight format
    matches TF's instruction-based EquivariantLinear exactly.
    """
    print("\n[PT] Generating Equivariant Linear data...")
    torch.manual_seed(SEED)
    batch = 5

    irreps_in = "4x0e + 2x1o + 1x2e"
    irreps_out = "4x0e + 2x1o + 1x2e"

    linear = o3.Linear(irreps_in, irreps_out)
    linear = linear.double().to(DEVICE)
    linear.weight.data.normal_()

    x = torch.randn(batch, o3.Irreps(irreps_in).dim, dtype=torch.float64, device=DEVICE)
    y = linear(x)

    save('equiv_linear',
         x=x.cpu().numpy(),
         weight_flat=linear.weight.data.cpu().numpy(),
         weight_numel=np.array(linear.weight_numel),
         y=y.cpu().detach().numpy(),
         irreps_in_str=irreps_in,
         irreps_out_str=irreps_out)


def gen_tensor_product_full():
    """Save TensorProduct (full) reference data.

    FullTensorProduct has no learnable weights. We save:
    - inputs and output
    - output irreps string (auto-computed by e3nn)
    - instruction info for verification
    """
    print("\n[PT] Generating TensorProduct Full data...")
    np.random.seed(SEED + 1)
    batch = 5

    irreps1 = "4x0e + 2x1o"
    irreps2 = "3x0e + 1x1o"

    ir1 = o3.Irreps(irreps1)
    ir2 = o3.Irreps(irreps2)

    tp = o3.FullTensorProduct(ir1, ir2)
    tp = tp.double().to(DEVICE)
    irreps_out = str(tp.irreps_out)

    x1 = np.random.randn(batch, ir1.dim).astype(np.float64)
    x2 = np.random.randn(batch, ir2.dim).astype(np.float64)

    y = tp(torch.from_numpy(x1).double().to(DEVICE), torch.from_numpy(x2).double().to(DEVICE)).cpu().detach().numpy()

    # Save instruction info
    instr_data = []
    for ins in tp.instructions:
        instr_data.append([
            ins.i_in1, ins.i_in2, ins.i_out,
            ir1[ins.i_in1].ir.l, ir2[ins.i_in2].ir.l, tp.irreps_out[ins.i_out].ir.l,
            ir1[ins.i_in1].mul, ir2[ins.i_in2].mul, tp.irreps_out[ins.i_out].mul,
        ])

    save('tp_full',
         x1=x1, x2=x2, y=y,
         irreps1_str=irreps1, irreps2_str=irreps2, irreps_out_str=irreps_out,
         instructions=np.array(instr_data, dtype=np.int64))


def gen_fully_connected_tp():
    """Save FullyConnectedTensorProduct reference data.

    Saves per-instruction weights (each is shape (mul_out, mul1, mul2))
    and instruction info for alignment.
    """
    print("\n[PT] Generating FullyConnectedTP data...")
    np.random.seed(SEED + 2)
    batch = 5

    irreps1 = "2x0e + 1x1o"
    irreps2 = "1x1o"
    irreps_out = "2x0e + 2x1o + 1x2e"

    ir1 = o3.Irreps(irreps1)
    ir2 = o3.Irreps(irreps2)
    ir_out = o3.Irreps(irreps_out)

    fc = o3.FullyConnectedTensorProduct(ir1, ir2, ir_out, internal_weights=True)
    fc = fc.double().to(DEVICE)

    x1 = np.random.randn(batch, ir1.dim).astype(np.float64)
    x2 = np.random.randn(batch, ir2.dim).astype(np.float64)

    y = fc(torch.from_numpy(x1).double().to(DEVICE), torch.from_numpy(x2).double().to(DEVICE)).cpu().detach().numpy()

    # Save per-instruction weights
    # e3nn stores weights as a flat vector in (mul1, mul2, mul_out) row-major order
    # We need to reshape correctly and then transpose to (mul_out, mul1, mul2) for TF
    weight_list = []
    instr_data = []
    offset = 0
    for ins in fc.instructions:
        mul_out = ir_out[ins.i_out].mul
        mul1 = ir1[ins.i_in1].mul
        mul2 = ir2[ins.i_in2].mul
        e3nn_path_shape = (mul1, mul2, mul_out)  # e3nn's internal layout
        size = int(np.prod(e3nn_path_shape))

        # Extract weight slice and reshape in e3nn's (mul1, mul2, mul_out) order
        w_flat = fc.weight.data.cpu().numpy()
        w_e3nn = w_flat[offset:offset + size].reshape(e3nn_path_shape)
        # Transpose to TF's expected (mul_out, mul1, mul2) layout
        w_tf = w_e3nn.transpose(2, 0, 1)
        weight_list.append(w_tf)

        instr_data.append([
            ins.i_in1, ins.i_in2, ins.i_out,
            ir1[ins.i_in1].ir.l, ir2[ins.i_in2].ir.l, ir_out[ins.i_out].ir.l,
            mul1, mul2, mul_out,
        ])
        offset += size

    save('fc_tp',
         x1=x1, x2=x2, y=y,
         irreps1_str=irreps1, irreps2_str=irreps2, irreps_out_str=irreps_out,
         instructions=np.array(instr_data, dtype=np.int64),
         n_instructions=np.array(len(weight_list)),
         **{f'w_{i}': w for i, w in enumerate(weight_list)})


def gen_linear_readout():
    """Save LinearReadoutBlock reference data."""
    print("\n[PT] Generating LinearReadout data...")
    np.random.seed(SEED + 3)
    batch = 10

    irreps_in = "8x0e + 4x1o + 2x2e"

    block = PT_Readout(o3.Irreps(irreps_in), o3.Irreps("1x0e"))
    block = block.double().to(DEVICE)  # Move model to GPU

    x = np.random.randn(batch, o3.Irreps(irreps_in).dim).astype(np.float64)
    w = block.linear.weight.data.cpu().numpy() if hasattr(block.linear, 'weight') else None
    b = block.linear.bias.data.cpu().numpy() if hasattr(block.linear, 'bias') and block.linear.bias is not None else None

    y = block(torch.from_numpy(x).double().to(DEVICE)).cpu().detach().numpy()

    data = dict(x=x, y=y, irreps_in_str=irreps_in)
    if w is not None:
        data['weight'] = w
    if b is not None:
        data['bias'] = b
    save('readout', **data)


def gen_atomic_energies():
    """Save AtomicEnergiesBlock reference data."""
    print("\n[PT] Generating AtomicEnergies data...")
    from mace.modules.blocks import AtomicEnergiesBlock as PT_AtomicEnergies

    # Create atomic energies for elements H(1), C(6), O(8)
    num_elements = 10
    atomic_energies = np.zeros(num_elements, dtype=np.float64)
    atomic_energies[1] = -13.6    # H
    atomic_energies[6] = -1029.3  # C
    atomic_energies[8] = -2042.0  # O

    pt_block = PT_AtomicEnergies(atomic_energies=torch.from_numpy(atomic_energies).double())

    # Test with one-hot node attributes
    batch = 5
    # Random element indices
    np.random.seed(SEED + 4)
    z_indices = np.random.randint(0, num_elements, size=batch)
    node_attrs = np.zeros((batch, num_elements), dtype=np.float64)
    node_attrs[np.arange(batch), z_indices] = 1.0

    y = pt_block(torch.from_numpy(node_attrs).double()).detach().numpy()

    save('atomic_energies',
         atomic_energies=atomic_energies,
         node_attrs=node_attrs,
         y=y,
         z_indices=z_indices,
         num_elements=np.array(num_elements))


def main():
    print("=" * 60)
    print(" Generate PyTorch-MACE Reference Data")
    print("=" * 60)
    print(f" Seed: {SEED}")
    print(f" Output dir: {OUT_DIR}")

    try:
        from e3nn import o3
        print(f" e3nn available")
    except ImportError:
        print(" ERROR: e3nn not available!")
        return

    gen_irreps()
    gen_spherical_harmonics()
    gen_cg_coefficients()
    gen_equivariant_linear()
    gen_tensor_product_full()
    gen_fully_connected_tp()
    gen_linear_readout()
    gen_atomic_energies()

    print("\n" + "=" * 60)
    print(" All reference data generated!")
    print("=" * 60)


if __name__ == "__main__":
    main()
