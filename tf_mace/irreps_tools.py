"""
Irreps Tools for MACE-TF
=========================

Utility functions for irreps manipulation:
- reshape_irreps: flat [batch, irreps.dim] -> [batch, num_features, total_dim]
- tp_out_irreps_with_instructions: compute TP output irreps and instructions
"""

import tensorflow as tf
from typing import Tuple, List
from .irreps import Irrep, Irreps


def reshape_irreps(tensor: tf.Tensor, irreps: Irreps) -> tf.Tensor:
    """Reshape flat irreps tensor to 3D format for SymmetricContraction.

    [batch, irreps.dim] -> [batch, num_features, total_dim]

    For each irrep block: [batch, mul*dim] -> [batch, mul, dim]
    Then concatenate along dim=-1: [batch, num_features, sum(dim)]

    All irrep blocks must share the same mul (num_features).
    """
    batch = tf.shape(tensor)[0]
    out_parts = []
    offset = 0
    for mul, ir in irreps:
        d = ir.dim
        field = tensor[:, offset:offset + mul * d]
        field = tf.reshape(field, [batch, mul, d])
        out_parts.append(field)
        offset += mul * d
    return tf.concat(out_parts, axis=-1)


def tp_out_irreps_with_instructions(
    irreps1: Irreps,
    irreps2: Irreps,
    target_irreps: Irreps,
) -> Tuple[Irreps, List[dict]]:
    """Compute output irreps and uvu instructions for TensorProduct.

    Matches e3nn's tp_out_irreps_with_instructions:
    - Iterate over (i_in1, i_in2) pairs
    - For each pair, compute CG decomposition ir_in * ir_edge
    - Only keep outputs that appear in target_irreps
    - Use uvu mode: path_shape = (mul1, mul2), mul_out = mul1
    - Sort output irreps and adjust instruction indices

    Returns:
        irreps_out: sorted output Irreps
        instructions: list of instruction dicts for TensorProductUVU
    """
    # Collect possible output irreps and instructions
    irreps_out_list: List[Tuple[int, Irrep]] = []
    raw_instructions = []

    for i, (mul1, ir_in) in enumerate(irreps1):
        for j, (mul2, ir_edge) in enumerate(irreps2):
            # CG decomposition: |l1-l2| <= L <= l1+l2
            for ir_out in ir_in * ir_edge:
                if ir_out in target_irreps:
                    k = len(irreps_out_list)
                    irreps_out_list.append((mul1, ir_out))
                    raw_instructions.append({
                        'i_in1': i,
                        'i_in2': j,
                        'i_out': k,
                        'l1': ir_in.l,
                        'l2': ir_edge.l,
                        'L': ir_out.l,
                        'mul1': mul1,
                        'mul2': mul2,
                        'mul_out': mul1,
                        'path_shape': (mul1, mul2),
                        'has_weight': True,
                    })

    # Sort output irreps by (L, p) to match e3nn
    # Build sorted irreps and permutation
    indexed = list(enumerate(irreps_out_list))
    # Sort by (l, p) of the irrep, then by original order
    indexed.sort(key=lambda x: (x[1][1].l, x[1][1].p, x[0]))

    perm = [0] * len(irreps_out_list)
    sorted_list = []
    for new_idx, (old_idx, (mul, ir)) in enumerate(indexed):
        perm[old_idx] = new_idx
        sorted_list.append((mul, ir))

    irreps_out_sorted = Irreps(sorted_list)

    # Adjust instruction output indices
    instructions = []
    for instr in raw_instructions:
        new_instr = dict(instr)
        new_instr['i_out'] = perm[instr['i_out']]
        instructions.append(new_instr)

    # Sort by i_out
    instructions.sort(key=lambda x: (x['i_out'], x['i_in1'], x['i_in2']))

    return irreps_out_sorted, instructions
