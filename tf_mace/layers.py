"""
Equivariant Linear Layer and Tensor Products
=============================================

Implements E(3)-equivariant neural network operations:

1. EquivariantLinear: Block-diagonal linear transformation
2. FullTensorProduct: Unweighted tensor product (auto output irreps)
3. TensorProduct: General equivariant tensor product with instructions
4. FullyConnectedTensorProduct: Weighted tensor product

Alignment Target:
- EquivariantLinear <-> e3nn.o3.Linear
- FullTensorProduct <-> e3nn.o3.FullTensorProduct
- FullyConnectedTensorProduct <-> e3nn.o3.FullyConnectedTensorProduct
"""

import math

import tensorflow as tf
import numpy as np
from typing import List, Optional, Tuple, Union, Dict
from .irreps import Irrep, Irreps


class EquivariantLinear(tf.keras.layers.Layer):
    """
    E(3)-equivariant linear layer (instruction-based, matches e3nn.o3.Linear).

    Applies per-instruction linear transformations that preserve equivariance.
    Supports both simplified and non-simplified irreps.

    Weight layout: single flat parameter, with per-instruction views.
    Each instruction maps input slice i_in to output slice i_out with
    path_weight * einsum('mi,bid->bmd', w, x_reshaped).
    """

    def __init__(
        self,
        irreps_in: Union[str, Irreps],
        irreps_out: Union[str, Irreps],
        bias: bool = True,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.irreps_in = Irreps(irreps_in) if isinstance(irreps_in, str) else irreps_in
        self.irreps_out = Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out
        self.use_bias = bias

        # Validate: output l values must be subset of input l values
        input_ls = set(ir.l for _, ir in self.irreps_in)
        output_ls = set(ir.l for _, ir in self.irreps_out)
        assert output_ls.issubset(input_ls), \
            f"Output l values must be subset of input: {output_ls} vs {input_ls}"

        # Build instructions matching e3nn.o3.Linear
        # e3nn path_weight = alpha^(-0.5), where alpha = sum of mul_in
        # for all input irreps contributing to the same output irrep.
        # This is NOT 1/sqrt(mul_in) per instruction.
        self.instructions = []
        weight_numel = 0

        # First pass: compute alpha for each output irrep
        alpha = {}
        for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
            total_mul_in = 0
            for i_in, (mul_in, ir_in) in enumerate(self.irreps_in):
                if ir_in.l == ir_out.l and ir_in.p == ir_out.p:
                    total_mul_in += mul_in
            alpha[i_out] = total_mul_in

        # Second pass: build instructions with correct path_weight
        for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
            for i_in, (mul_in, ir_in) in enumerate(self.irreps_in):
                if ir_in.l == ir_out.l and ir_in.p == ir_out.p:
                    path_weight = 1.0 / math.sqrt(alpha[i_out])
                    self.instructions.append({
                        'i_in': i_in,
                        'i_out': i_out,
                        'path_shape': (mul_in, mul_out),
                        'path_weight': path_weight,
                        'weight_offset': weight_numel,
                    })
                    weight_numel += mul_in * mul_out

        self.weight_numel = weight_numel
        self.weight = self.add_weight(
            name='weight',
            shape=(weight_numel,),
            initializer=tf.initializers.GlorotUniform(),
            trainable=True,
            dtype=self.dtype
        )

        # Bias: only for l=0 outputs, flat parameter
        self.bias_numel = 0
        if bias:
            for mul_out, ir_out in self.irreps_out:
                if ir_out.l == 0:
                    self.bias_numel += mul_out
            if self.bias_numel > 0:
                self.bias = self.add_weight(
                    name='bias',
                    shape=(self.bias_numel,),
                    initializer='zeros',
                    trainable=True,
                    dtype=self.dtype
                )
            else:
                self.use_bias = False

        # Precompute slices for efficiency
        self._in_slices = self.irreps_in.slices()
        self._out_slices = self.irreps_out.slices()

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        inputs = tf.cast(inputs, self.dtype)
        batch_size = tf.shape(inputs)[0]
        output = tf.zeros([batch_size, self.irreps_out.dim], dtype=self.dtype)

        for ins in self.instructions:
            i_in = ins['i_in']
            i_out = ins['i_out']
            mul_in, mul_out = ins['path_shape']
            path_weight = ins['path_weight']
            d = self.irreps_in[i_in][1].dim  # 2*l+1

            # Extract input slice and reshape to (batch, mul_in, d)
            in_slice = self._in_slices[i_in]
            x = inputs[..., in_slice]
            x = tf.reshape(x, [batch_size, mul_in, d])

            # Get weight view and reshape to (mul_in, mul_out)
            offset = ins['weight_offset']
            w = self.weight[offset:offset + mul_in * mul_out]
            w = tf.reshape(w, [mul_in, mul_out])

            # Apply: path_weight * einsum('io,bid->bod', w, x)
            # e3nn convention: einsum('uw,zui->zwi', w, x) contracts over first axis of w
            out = path_weight * tf.einsum('io,bid->bod', w, x)
            out = tf.reshape(out, [batch_size, mul_out * d])

            # Add to output slice
            out_slice = self._out_slices[i_out]
            padding_before = tf.zeros([batch_size, out_slice.start], dtype=self.dtype)
            padding_after = tf.zeros([batch_size, self.irreps_out.dim - out_slice.stop], dtype=self.dtype)
            padded = tf.concat([padding_before, out, padding_after], axis=-1)
            output = output + padded

        # Add bias (only for l=0 outputs)
        if self.use_bias and self.bias_numel > 0:
            bias_offset = 0
            for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
                if ir_out.l == 0:
                    out_slice = self._out_slices[i_out]
                    b = self.bias[bias_offset:bias_offset + mul_out]
                    padding_before = tf.zeros([batch_size, out_slice.start], dtype=self.dtype)
                    padding_after = tf.zeros([batch_size, self.irreps_out.dim - out_slice.stop], dtype=self.dtype)
                    padded = tf.concat([padding_before, tf.broadcast_to(b, [batch_size, mul_out]), padding_after], axis=-1)
                    output = output + padded
                    bias_offset += mul_out

        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            'irreps_in': str(self.irreps_in),
            'irreps_out': str(self.irreps_out),
            'bias': self.use_bias,
        })
        return config


def _compute_full_tp_output_irreps(irreps_in1: Irreps, irreps_in2: Irreps) -> Irreps:
    """
    Compute output irreps for FullTensorProduct.

    Matches e3nn's FullTensorProduct ordering:
    - Instructions are generated in (i_in1, i_in2, L) order
    - Output irreps are sorted by (L, p), with same (L, p) blocks
      ordered by instruction generation order
    - Each instruction creates a separate output irrep block
    """
    # First, generate all instructions in (i_in1, i_in2, L) order
    raw_instructions = []
    for i_in1, (mul1, ir1) in enumerate(irreps_in1):
        for i_in2, (mul2, ir2) in enumerate(irreps_in2):
            l1, l2 = ir1.l, ir2.l
            p1, p2 = ir1.p, ir2.p
            p_out = p1 * p2

            for L in range(abs(l1 - l2), l1 + l2 + 1):
                raw_instructions.append({
                    'i_in1': i_in1,
                    'i_in2': i_in2,
                    'l1': l1,
                    'l2': l2,
                    'L': L,
                    'p_out': p_out,
                    'mul1': mul1,
                    'mul2': mul2,
                    'mul_out': mul1 * mul2,
                })

    # Sort by (L, p_out) to match e3nn's output ordering
    # e3nn sorts: L ascending, then p=-1 (odd) before p=1 (even)
    # Within same (L, p), maintain instruction generation order
    sorted_instructions = sorted(
        enumerate(raw_instructions),
        key=lambda x: (x[1]['L'], x[1]['p_out'], x[0])
    )

    # Build output irreps and instruction-to-output mapping
    output_parts = []
    instr_to_out = {}  # original instruction index -> output index
    for out_idx, (orig_idx, instr) in enumerate(sorted_instructions):
        output_parts.append((instr['mul_out'], Irrep(instr['L'], instr['p_out'])))
        instr_to_out[orig_idx] = out_idx

    irreps_out = Irreps(output_parts)
    return irreps_out, raw_instructions, instr_to_out


def _compute_fc_tp_instructions(irreps_in1, irreps_in2, irreps_out):
    """
    Compute instructions for FullyConnectedTensorProduct.

    Matches e3nn's instruction ordering: iterate over (i_in1, i_in2, i_out).
    Also computes path_weight normalization for each instruction.

    path_weight = sqrt(alpha) where alpha = (2L+1) / sum(mul1_j * mul2_j)
    for all instructions j with the same i_out.
    """
    instructions = []

    for i_in1, (mul1, ir1) in enumerate(irreps_in1):
        for i_in2, (mul2, ir2) in enumerate(irreps_in2):
            l1, l2 = ir1.l, ir2.l
            p1, p2 = ir1.p, ir2.p

            for i_out, (mul_out, ir_out) in enumerate(irreps_out):
                L = ir_out.l
                p_out = ir_out.p

                if abs(l1 - l2) <= L <= l1 + l2 and p1 * p2 == p_out:
                    instructions.append({
                        'i_in1': i_in1,
                        'i_in2': i_in2,
                        'i_out': i_out,
                        'l1': l1,
                        'l2': l2,
                        'L': L,
                        'mul1': mul1,
                        'mul2': mul2,
                        'mul_out': mul_out,
                        'path_shape': (mul_out, mul1, mul2),
                    })

    # Compute path_weight for each instruction
    # alpha = (2L+1) / sum(mul1_j * mul2_j for all j with same i_out)
    for instr in instructions:
        i_out = instr['i_out']
        L = instr['L']
        denom = sum(
            ins['mul1'] * ins['mul2']
            for ins in instructions
            if ins['i_out'] == i_out
        )
        alpha = (2 * L + 1) / denom
        instr['path_weight'] = float(np.sqrt(alpha))

    return instructions


class FullTensorProduct(tf.keras.layers.Layer):
    """
    Full tensor product without learnable weights.

    Computes all valid (l1, l2) -> L couplings. Output irreps are
    automatically determined from input irreps, sorted by (L, p) to
    match e3nn's FullTensorProduct ordering.

    Alignment Target: e3nn.o3.FullTensorProduct
    """

    def __init__(
        self,
        irreps_in1: Union[str, Irreps],
        irreps_in2: Union[str, Irreps],
        cg_cache=None,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.irreps_in1 = Irreps(irreps_in1) if isinstance(irreps_in1, str) else irreps_in1
        self.irreps_in2 = Irreps(irreps_in2) if isinstance(irreps_in2, str) else irreps_in2

        # Auto-compute output irreps with e3nn-compatible ordering
        self.irreps_out, self._raw_instructions, self._instr_to_out = \
            _compute_full_tp_output_irreps(self.irreps_in1, self.irreps_in2)

        # CG coefficient cache
        if cg_cache is None:
            from .cg_coefficients import CGCoefficientCache
            self.cg_cache = CGCoefficientCache(dtype=dtype)
        else:
            self.cg_cache = cg_cache

        # Build sorted instructions matching output order
        self.instructions = []
        self._build_instructions()

    def _build_instructions(self):
        """Build instruction list matching e3nn's FullTensorProduct output order."""
        for orig_idx, instr in enumerate(self._raw_instructions):
            out_idx = self._instr_to_out[orig_idx]
            self.instructions.append({
                'i_in1': instr['i_in1'],
                'i_in2': instr['i_in2'],
                'i_out': out_idx,
                'l1': instr['l1'],
                'l2': instr['l2'],
                'L': instr['L'],
                'mul1': instr['mul1'],
                'mul2': instr['mul2'],
                'mul_out': instr['mul_out'],
            })

    def call(self, inputs: Tuple[tf.Tensor, tf.Tensor]) -> tf.Tensor:
        """
        Compute full tensor product.

        Args:
            inputs: Tuple of (input1, input2)

        Returns:
            output: (..., irreps_out.dim)
        """
        in1, in2 = inputs
        in1 = tf.cast(in1, self.dtype)
        in2 = tf.cast(in2, self.dtype)

        batch_size = tf.shape(in1)[0]
        in1_slices = self.irreps_in1.slices()
        in2_slices = self.irreps_in2.slices()
        out_slices = self.irreps_out.slices()

        # Initialize output
        output = tf.zeros([batch_size, self.irreps_out.dim], dtype=self.dtype)

        for instr in self.instructions:
            i1 = instr['i_in1']
            i2 = instr['i_in2']
            io = instr['i_out']
            l1, l2, L = instr['l1'], instr['l2'], instr['L']
            mul1, mul2 = instr['mul1'], instr['mul2']

            # Extract input slices
            x1 = in1[..., in1_slices[i1]]
            x2 = in2[..., in2_slices[i2]]

            # Reshape to (batch, mul, 2l+1)
            x1_r = tf.reshape(x1, [batch_size, mul1, 2 * l1 + 1])
            x2_r = tf.reshape(x2, [batch_size, mul2, 2 * l2 + 1])

            # Get wigner_3j as 3D and scale by sqrt(2L+1)
            # e3nn FullTensorProduct uses sqrt(2L+1) * wigner_3j internally
            cg_3d = self.cg_cache.get_3d(l1, l2, L)
            cg_3d = tf.constant(cg_3d, dtype=self.dtype)
            scale = tf.cast(tf.sqrt(tf.cast(2 * L + 1, self.dtype)), self.dtype)
            cg_3d = cg_3d * scale

            # CG contraction
            contracted = tf.einsum('bmi,bnj,ijk->bmnk', x1_r, x2_r, cg_3d)

            # Reshape to (batch, mul1*mul2*(2L+1))
            result = tf.reshape(contracted, [batch_size, mul1 * mul2 * (2 * L + 1)])

            # Place into output slice
            out_slice = out_slices[io]
            output = tf.tensor_scatter_nd_add(
                output,
                tf.expand_dims(tf.range(batch_size), 1),
                tf.concat([
                    tf.zeros([batch_size, out_slice.start], dtype=self.dtype),
                    result,
                    tf.zeros([batch_size, self.irreps_out.dim - out_slice.stop], dtype=self.dtype)
                ], axis=-1)
            )

        return output

    def get_config(self):
        config = super().get_config()
        config.update({
            'irreps_in1': str(self.irreps_in1),
            'irreps_in2': str(self.irreps_in2),
        })
        return config


class FullyConnectedTensorProduct(tf.keras.layers.Layer):
    """
    Fully-connected tensor product with learned weights.

    For each instruction (i_in1, i_in2, i_out), a weight matrix of shape
    (mul_out, mul1, mul2) mixes the mul1*mul2 paths into mul_out output channels.

    Alignment Target: e3nn.o3.FullyConnectedTensorProduct
    """

    def __init__(
        self,
        irreps_in1: Union[str, Irreps],
        irreps_in2: Union[str, Irreps],
        irreps_out: Union[str, Irreps],
        cg_cache=None,
        internal_weights: bool = True,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.irreps_in1 = Irreps(irreps_in1) if isinstance(irreps_in1, str) else irreps_in1
        self.irreps_in2 = Irreps(irreps_in2) if isinstance(irreps_in2, str) else irreps_in2
        self.irreps_out = Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out
        self.internal_weights = internal_weights

        # CG coefficient cache
        if cg_cache is None:
            from .cg_coefficients import CGCoefficientCache
            self.cg_cache = CGCoefficientCache(dtype=dtype)
        else:
            self.cg_cache = cg_cache

        # Build instructions
        self.instructions = _compute_fc_tp_instructions(
            self.irreps_in1, self.irreps_in2, self.irreps_out)

        # Initialize weights
        self.tp_weights = []
        if internal_weights:
            self._init_weights()

    def _init_weights(self):
        """Initialize learnable weights for each instruction."""
        for idx, instr in enumerate(self.instructions):
            mul_out = instr['mul_out']
            mul1 = instr['mul1']
            mul2 = instr['mul2']

            w = self.add_weight(
                name=f'tp_weight_{idx}',
                shape=(mul_out, mul1, mul2),
                initializer=tf.initializers.GlorotUniform(),
                trainable=True,
                dtype=self.dtype
            )
            self.tp_weights.append(w)

    def call(self, inputs, external_weights=None):
        """
        Compute fully-connected tensor product.

        Args:
            inputs: Tuple of (input1, input2) or single input1
            external_weights: Optional [batch, weight_numel] tensor for per-edge weights.
                              When provided, internal weights are ignored and weights
                              are split per instruction from this flat vector.

        Returns:
            output: (..., irreps_out.dim)
        """
        if isinstance(inputs, (list, tuple)):
            in1, in2 = inputs
        else:
            raise ValueError("FullyConnectedTensorProduct.call expects a tuple of (in1, in2)")

        in1 = tf.cast(in1, self.dtype)
        in2 = tf.cast(in2, self.dtype)

        batch_size = tf.shape(in1)[0]
        in1_slices = self.irreps_in1.slices()
        in2_slices = self.irreps_in2.slices()
        out_slices = self.irreps_out.slices()

        # Initialize output
        output = tf.zeros([batch_size, self.irreps_out.dim], dtype=self.dtype)

        if external_weights is not None:
            # Split flat external weights per instruction
            external_weights = tf.cast(external_weights, self.dtype)
            offset = 0
            weight_per_instr = []
            for instr in self.instructions:
                mul_out = instr['mul_out']
                mul1 = instr['mul1']
                mul2 = instr['mul2']
                size = mul_out * mul1 * mul2
                # e3nn flat weight order: (mul1, mul2, mul_out) row-major
                w_flat = external_weights[:, offset:offset + size]
                w = tf.reshape(w_flat, [batch_size, mul1, mul2, mul_out])
                # Transpose to (batch, mul_out, mul1, mul2) for einsum
                w = tf.transpose(w, [0, 3, 1, 2])
                weight_per_instr.append(w)
                offset += size

        for idx, instr in enumerate(self.instructions):
            i1 = instr['i_in1']
            i2 = instr['i_in2']
            io = instr['i_out']
            l1, l2, L = instr['l1'], instr['l2'], instr['L']
            mul1, mul2, mul_out = instr['mul1'], instr['mul2'], instr['mul_out']

            # Extract input slices
            x1 = in1[..., in1_slices[i1]]
            x2 = in2[..., in2_slices[i2]]

            # Reshape to (batch, mul, 2l+1)
            x1_r = tf.reshape(x1, [batch_size, mul1, 2 * l1 + 1])
            x2_r = tf.reshape(x2, [batch_size, mul2, 2 * l2 + 1])

            # Get raw wigner_3j (NO sqrt(2L+1) scaling for FC-TP)
            # e3nn FC-TP uses raw w3j, unlike FullTensorProduct which uses sqrt(2L+1)*w3j
            cg_3d = self.cg_cache.get_3d(l1, l2, L)
            cg_3d = tf.constant(cg_3d, dtype=self.dtype)

            # CG contraction: (batch, mul1, mul2, 2L+1)
            contracted = tf.einsum('bmi,bnj,ijk->bmnk', x1_r, x2_r, cg_3d)

            if external_weights is not None:
                # Per-edge weights: (batch, mul_out, mul1, mul2)
                w = weight_per_instr[idx]
                result = tf.einsum('bomn,bmnk->bok', w, contracted)
            else:
                # Shared internal weights: (mul_out, mul1, mul2)
                w = self.tp_weights[idx]
                result = tf.einsum('omn,bmnk->bok', w, contracted)

            # Apply path_weight normalization (e3nn normalization convention)
            result = result * tf.cast(instr['path_weight'], self.dtype)

            # Reshape to (batch, mul_out*(2L+1))
            result = tf.reshape(result, [batch_size, mul_out * (2 * L + 1)])

            # Add to output slice
            out_slice = out_slices[io]
            output = tf.tensor_scatter_nd_add(
                output,
                tf.expand_dims(tf.range(batch_size), 1),
                tf.concat([
                    tf.zeros([batch_size, out_slice.start], dtype=self.dtype),
                    result,
                    tf.zeros([batch_size, self.irreps_out.dim - out_slice.stop], dtype=self.dtype)
                ], axis=-1)
            )

        return output

    def set_weights_from_flat(self, flat_weight):
        """Load weights from a flat weight vector (e3nn format).

        e3nn stores FCTP weights as a single flat vector where each
        instruction's chunk is in (mul1, mul2, mul_out) row-major order.
        TF stores them as (mul_out, mul1, mul2) per instruction.

        Args:
            flat_weight: 1D numpy array of shape (weight_numel,)
        """
        flat_weight = np.asarray(flat_weight, dtype=str(self.dtype))
        offset = 0
        for idx, instr in enumerate(self.instructions):
            mul_out = instr['mul_out']
            mul1 = instr['mul1']
            mul2 = instr['mul2']
            size = mul_out * mul1 * mul2
            chunk = flat_weight[offset:offset + size]
            # e3nn layout: (mul1, mul2, mul_out) -> TF layout: (mul_out, mul1, mul2)
            w = chunk.reshape(mul1, mul2, mul_out).transpose(2, 0, 1)
            self.tp_weights[idx].assign(w)
            offset += size

    def get_config(self):
        config = super().get_config()
        config.update({
            'irreps_in1': str(self.irreps_in1),
            'irreps_in2': str(self.irreps_in2),
            'irreps_out': str(self.irreps_out),
            'internal_weights': self.internal_weights,
        })
        return config


class TensorProductUVU(tf.keras.layers.Layer):
    """e3nn.o3.TensorProduct in uvu mode with external weights.

    Key differences from FullyConnectedTensorProduct:
    - path_shape = (mul1, mul2), NOT (mul_out, mul1, mul2)
    - Uses sqrt(2L+1) * w3j for CG (like FullTensorProduct)
    - No path_weight normalization
    - mul_out == mul1 (uvu: unique-vertex-unique)

    Alignment Target: e3nn.o3.TensorProduct with uvu instructions
    """

    def __init__(
        self,
        irreps_in1: Union[str, Irreps],
        irreps_in2: Union[str, Irreps],
        irreps_out: Union[str, Irreps],
        instructions: Optional[List[dict]] = None,
        cg_cache=None,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.irreps_in1 = Irreps(irreps_in1) if isinstance(irreps_in1, str) else irreps_in1
        self.irreps_in2 = Irreps(irreps_in2) if isinstance(irreps_in2, str) else irreps_in2
        self.irreps_out = Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out

        if cg_cache is None:
            from .cg_coefficients import CGCoefficientCache
            self.cg_cache = CGCoefficientCache(dtype=dtype)
        else:
            self.cg_cache = cg_cache

        # Build instructions if not provided
        if instructions is None:
            instructions = self._build_instructions()
        self.instructions = instructions

        # Compute weight_numel
        self.weight_numel = sum(
            instr['path_shape'][0] * instr['path_shape'][1]
            for instr in self.instructions
            if instr.get('has_weight', True)
        )

    def _build_instructions(self):
        """Build uvu mode instructions matching e3nn's tp_out_irreps_with_instructions."""
        instructions = []
        for i_in1, (mul1, ir1) in enumerate(self.irreps_in1):
            for i_in2, (mul2, ir2) in enumerate(self.irreps_in2):
                l1, l2 = ir1.l, ir2.l
                p1, p2 = ir1.p, ir2.p

                for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
                    L = ir_out.l
                    p_out = ir_out.p

                    if abs(l1 - l2) <= L <= l1 + l2 and p1 * p2 == p_out and mul_out == mul1:
                        instructions.append({
                            'i_in1': i_in1,
                            'i_in2': i_in2,
                            'i_out': i_out,
                            'l1': l1,
                            'l2': l2,
                            'L': L,
                            'mul1': mul1,
                            'mul2': mul2,
                            'mul_out': mul_out,
                            'path_shape': (mul1, mul2),
                            'has_weight': True,
                        })
        # Sort by i_out to match e3nn ordering
        instructions.sort(key=lambda x: (x['i_out'], x['i_in1'], x['i_in2']))
        return instructions

    def call(self, inputs, tp_weights=None):
        """Compute tensor product with external per-edge weights.

        Args:
            inputs: Tuple of (input1, input2)
            tp_weights: [batch, weight_numel] per-edge weights

        Returns:
            output: (batch, irreps_out.dim)
        """
        if isinstance(inputs, (list, tuple)):
            in1, in2 = inputs
        else:
            raise ValueError("TensorProductUVU.call expects a tuple of (in1, in2)")

        in1 = tf.cast(in1, self.dtype)
        in2 = tf.cast(in2, self.dtype)
        if tp_weights is not None:
            tp_weights = tf.cast(tp_weights, self.dtype)

        batch_size = tf.shape(in1)[0]
        in1_slices = self.irreps_in1.slices()
        in2_slices = self.irreps_in2.slices()
        out_slices = self.irreps_out.slices()

        output = tf.zeros([batch_size, self.irreps_out.dim], dtype=self.dtype)

        w_offset = 0
        for idx, instr in enumerate(self.instructions):
            i1 = instr['i_in1']
            i2 = instr['i_in2']
            io = instr['i_out']
            l1, l2, L = instr['l1'], instr['l2'], instr['L']
            mul1, mul2, mul_out = instr['mul1'], instr['mul2'], instr['mul_out']
            path_shape = instr['path_shape']

            x1 = in1[..., in1_slices[i1]]
            x2 = in2[..., in2_slices[i2]]

            x1_r = tf.reshape(x1, [batch_size, mul1, 2 * l1 + 1])
            x2_r = tf.reshape(x2, [batch_size, mul2, 2 * l2 + 1])

            # CG: sqrt(2L+1) * w3j (same as FullTensorProduct)
            cg_3d = self.cg_cache.get_3d(l1, l2, L)
            cg_3d = tf.constant(cg_3d, dtype=self.dtype)
            scale = tf.cast(tf.sqrt(tf.cast(2 * L + 1, self.dtype)), self.dtype)
            cg_3d = cg_3d * scale

            # CG contraction
            contracted = tf.einsum('bmi,bnj,ijk->bmnk', x1_r, x2_r, cg_3d)

            if instr.get('has_weight', True) and tp_weights is not None and len(path_shape) == 2:
                # uvu mode: path_shape = (mul1, mul2)
                w_size = path_shape[0] * path_shape[1]
                w_flat = tp_weights[:, w_offset:w_offset + w_size]
                w = tf.reshape(w_flat, [batch_size, path_shape[0], path_shape[1]])
                w_offset += w_size
                result = tf.einsum('bmn,bmnk->bmk', w, contracted)
            elif instr.get('has_weight', True) and tp_weights is not None and len(path_shape) == 3:
                # uvw mode fallback
                w_size = path_shape[0] * path_shape[1] * path_shape[2]
                w_flat = tp_weights[:, w_offset:w_offset + w_size]
                w = tf.reshape(w_flat, [batch_size, path_shape[1], path_shape[2], path_shape[0]])
                w = tf.transpose(w, [0, 3, 1, 2])
                w_offset += w_size
                result = tf.einsum('bomn,bmnk->bok', w, contracted)
            else:
                # Unweighted path
                result = tf.reshape(contracted, [batch_size, mul1 * mul2, 2 * L + 1])
                result = tf.reduce_sum(result, axis=1, keepdims=True)

            result = tf.reshape(result, [batch_size, mul_out * (2 * L + 1)])

            out_slice = out_slices[io]
            output = tf.tensor_scatter_nd_add(
                output,
                tf.expand_dims(tf.range(batch_size), 1),
                tf.concat([
                    tf.zeros([batch_size, out_slice.start], dtype=self.dtype),
                    result,
                    tf.zeros([batch_size, self.irreps_out.dim - out_slice.stop], dtype=self.dtype)
                ], axis=-1)
            )

        return output
