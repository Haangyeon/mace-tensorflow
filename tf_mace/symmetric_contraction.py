"""
Symmetric Contraction Implementation
=====================================

Implements the symmetric contraction algorithm from MACE (Eq. 10-11 in paper).

This is THE CORE OPERATION of MACE that enables higher-order message passing.

The computation follows MACE's recursive einsum pattern:
1. Main contraction (nu=correlation): combines U_matrix, weights, features, and element encoding
2. Lower-order loop (nu=correlation-1 down to 1):
   a. Weighting: combine U_matrix, weights, element encoding -> add residual
   b. Features: contract with input features

Alignment Target: mace.modules.symmetric_contraction.SymmetricContraction
Numerical tolerance: < 1e-7 in float64 vs PyTorch MACE
"""

import tensorflow as tf
import numpy as np
from typing import Dict, List, Optional, Tuple, Union
from .irreps import Irreps, Irrep


class SymmetricContraction(tf.keras.layers.Layer):
    """
    Symmetric contraction layer matching MACE's implementation.

    For each output irrep, creates a Contraction sub-module that implements
    the recursive einsum computation from MACE Eq. 10-11.

    Args:
        irreps_in: Input irreps (e.g., "1x0e + 1x1o")
        irreps_out: Output irreps (e.g., "1x0e")
        correlation: Maximum correlation order (default: 3)
        num_elements: Number of element types for weight indexing
        dtype: Data type (default: float64)

    Input:
        x: (batch, num_features, coupling_dim) feature tensor
        y: (batch, num_elements) element encoding (one-hot or continuous)

    Output:
        (batch, irreps_out.dim) contracted features
    """

    def __init__(
        self,
        irreps_in: Union[str, Irreps],
        irreps_out: Union[str, Irreps],
        correlation: Union[int, Dict] = 3,
        num_elements: int = 1,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.irreps_in = Irreps(irreps_in) if isinstance(irreps_in, str) else irreps_in
        self.irreps_out = Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out

        if isinstance(correlation, dict):
            self.correlation_dict = {str(ir): c for ir, c in correlation.items()}
            self.max_correlation = max(correlation.values())
        else:
            self.correlation_dict = {str(ir): correlation for _, ir in self.irreps_out}
            self.max_correlation = correlation

        self.num_elements = num_elements
        self.contractions = []

        for i_out, (mul_out, ir_out) in enumerate(self.irreps_out):
            corr = self.correlation_dict.get(str(ir_out), self.max_correlation)
            contr = _Contraction(
                irreps_in=self.irreps_in,
                ir_out=ir_out,
                mul_out=mul_out,
                correlation=corr,
                num_elements=num_elements,
                dtype=dtype,
                name=f'contraction_{i_out}'
            )
            self.contractions.append(contr)

    def call(self, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        """
        Apply symmetric contraction.

        Args:
            x: (batch, num_features, coupling_dim) features
            y: (batch, num_elements) element encoding

        Returns:
            (batch, irreps_out.dim) contracted output
        """
        x = tf.cast(x, self.dtype)
        y = tf.cast(y, self.dtype)

        outputs = []
        for contr in self.contractions:
            out_block = contr(x, y)
            outputs.append(out_block)

        return tf.concat(outputs, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({
            'irreps_in': str(self.irreps_in),
            'irreps_out': str(self.irreps_out),
            'correlation': self.max_correlation,
            'num_elements': self.num_elements,
        })
        return config


class _Contraction(tf.keras.layers.Layer):
    """
    Single-output contraction matching MACE's Contraction class.

    Implements the recursive einsum computation for one output irrep.

    The computation flow (for correlation=2, l_out=0):
        Step 1 (main, nu=2):
            out = einsum("wik,ekc,bci,be -> bcw", U2, W_max, x, y)
        Step 2 (nu=1):
            c_tensor = einsum("wk,ekc,be->bcw", U1, W_0, y) + out
            out = einsum("bci,bci->bc", c_tensor, x)

    For l_out > 0, the einsum patterns have additional leading dimensions.
    """

    def __init__(
        self,
        irreps_in: Irreps,
        ir_out: Irrep,
        mul_out: int,
        correlation: int,
        num_elements: int,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.ir_out = ir_out
        self.mul_out = mul_out
        self.correlation = correlation
        self.num_elements = num_elements

        # num_features = number of scalar (l=0) channels in irreps_in
        self.num_features = sum(mul for mul, ir in irreps_in if ir.l == 0)

        # coupling_irreps = irreps without multiplicities (matching MACE's convention)
        # MACE: self.coupling_irreps = o3.Irreps([irrep.ir for irrep in irreps_in])
        self.coupling_irreps = Irreps([(1, ir) for _, ir in irreps_in])

        # coupling_dim = dimension of coupling_irreps (NOT irreps_in.dim)
        # For 4x0e+4x1o+4x2e: coupling_irreps = 0e+1o+2e, dim=9
        # Input x has shape (batch, num_features, coupling_irreps.dim)
        self.coupling_dim = self.coupling_irreps.dim

        # l_out determines the einsum pattern
        self.l_out = ir_out.l
        self.m = min(self.l_out, 1)  # 0 for scalars, 1 for non-scalars

        # Build einsum patterns
        self._build_einsum_patterns()

        # U_matrices and weights will be set externally via set_U_matrix / set_weights
        # or computed from reference data during alignment testing
        self.U_matrices = {}
        self.weights_max = None
        self.weights_list = []

    def _build_einsum_patterns(self):
        """Build einsum pattern strings matching MACE's convention."""
        ALPHABET = ["w", "x", "v", "n", "z", "r", "t", "y", "u", "o", "p", "s"]
        m = self.m
        corr = self.correlation

        # Main einsum: combines U_matrix, weights, features, element encoding
        # Pattern: "{ALPHABET[:corr+m-1]}ik,ekc,bci,be -> bc{ALPHABET[:corr+m-1]}"
        main_in = "".join(ALPHABET[:corr + m - 1])
        self.einsum_main = f"{main_in}ik,ekc,bci,be -> bc{main_in}"

        # Lower-order einsums
        self.einsum_weighting = {}
        self.einsum_features = {}

        for i in range(1, corr):
            # Weighting: "{ALPHABET[:i+m]}k,ekc,be->bc{ALPHABET[:i+m]}"
            w_in = "".join(ALPHABET[:i + m])
            self.einsum_weighting[i] = f"{w_in}k,ekc,be->bc{w_in}"

            # Features: "bc{ALPHABET[:i-1+m]}i,bci->bc{ALPHABET[:i-1+m]}"
            f_in = "".join(ALPHABET[:i - 1 + m])
            self.einsum_features[i] = f"bc{f_in}i,bci->bc{f_in}"

    def set_U_matrix(self, nu: int, U: np.ndarray):
        """Set U_matrix for correlation order nu (from PT reference data)."""
        self.U_matrices[nu] = tf.constant(U, dtype=self.dtype)

    def set_weights_from_numpy(self, weights_max: np.ndarray, weights_list: list):
        """Set weights from numpy arrays (from PT reference data)."""
        self.weights_max = self.add_weight(
            name='weights_max',
            shape=weights_max.shape,
            initializer=tf.initializers.Constant(weights_max),
            trainable=True,
            dtype=self.dtype
        )
        self.weights_list = []
        for i, w in enumerate(weights_list):
            w_var = self.add_weight(
                name=f'weights_{i}',
                shape=w.shape,
                initializer=tf.initializers.Constant(w),
                trainable=True,
                dtype=self.dtype
            )
            self.weights_list.append(w_var)

    def init_random_weights(self):
        """Initialize weights with random values (for standalone use)."""
        if self.correlation not in self.U_matrices or self.weights_max is not None:
            return

        U_corr = self.U_matrices[self.correlation]
        num_params_corr = U_corr.shape[-1]

        self.weights_max = self.add_weight(
            name='weights_max',
            shape=(self.num_elements, num_params_corr, self.num_features),
            initializer=tf.initializers.RandomNormal(
                stddev=1.0 / np.sqrt(self.num_features)
            ),
            trainable=True,
            dtype=self.dtype
        )

        self.weights_list = []
        for i in range(1, self.correlation):
            U_i = self.U_matrices[i]
            num_params_i = U_i.shape[-1]
            w = self.add_weight(
                name=f'weights_{i}',
                shape=(self.num_elements, num_params_i, self.num_features),
                initializer=tf.initializers.RandomNormal(
                    stddev=1.0 / np.sqrt(self.num_features)
                ),
                trainable=True,
                dtype=self.dtype
            )
            self.weights_list.append(w)

    def call(self, x: tf.Tensor, y: tf.Tensor) -> tf.Tensor:
        """
        Compute contraction for this output channel.

        Args:
            x: (batch, num_features, coupling_dim) features
            y: (batch, num_elements) element encoding

        Returns:
            (batch, mul_out * (2*l_out+1)) output for this irrep
        """
        # Main contraction (nu = correlation)
        U_corr = self.U_matrices[self.correlation]

        out = tf.einsum(
            self.einsum_main,
            U_corr, self.weights_max, x, y
        )

        # Lower-order contractions (nu = correlation-1 down to 1)
        # MACE iterates from high to low: first U_{corr-1}, then U_{corr-2}, ...
        for i in range(self.correlation - 1, 0, -1):
            U_i = self.U_matrices[i]
            # weights_list is 0-indexed: weights_list[0] is for nu=corr-1, etc.
            w_idx = self.correlation - 1 - i
            w_i = self.weights_list[w_idx]

            # Weighting: combine U, weights, element encoding
            c_tensor = tf.einsum(
                self.einsum_weighting[i],
                U_i, w_i, y
            )

            # Residual connection
            c_tensor = c_tensor + out

            # Feature contraction
            out = tf.einsum(
                self.einsum_features[i],
                c_tensor, x
            )

        # Reshape to (batch, mul_out * (2*l_out+1))
        out_dim = self.mul_out * (2 * self.l_out + 1)
        batch_size = tf.shape(x)[0]
        out = tf.reshape(out, [batch_size, out_dim])

        return out
