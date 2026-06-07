"""
TensorFlow implementation of Radial Pipeline modules
=====================================================

BesselBasis, PolynomialCutoff, FullyConnectedNet (e3nn-style)
"""

import numpy as np
import tensorflow as tf
from typing import List, Optional


class BesselBasis(tf.keras.layers.Layer):
    """Bessel basis functions: prefactor * sin(bessel_weights * x) / x

    Equation (7) from MACE paper.
    """

    def __init__(self, r_max: float, num_basis: int = 8, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.r_max_val = r_max
        self.num_basis = num_basis

        # bessel_weights = pi / r_max * linspace(1, num_basis, num_basis)
        bessel_weights = np.pi / r_max * np.linspace(1.0, num_basis, num_basis)
        self.bessel_weights = tf.constant(bessel_weights, dtype=dtype)

        # prefactor = sqrt(2 / r_max)
        self.prefactor = tf.constant(np.sqrt(2.0 / r_max), dtype=dtype)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        """x: [..., 1] -> [..., num_basis]"""
        x = tf.cast(x, self.dtype)
        numerator = tf.sin(self.bessel_weights * x)  # [..., num_basis]
        return self.prefactor * (numerator / x)


class PolynomialCutoff(tf.keras.layers.Layer):
    """Polynomial cutoff: goes from 1 to 0 as x goes from 0 to r_max.

    Equation (8) from MACE paper.
    envelope = 1 - (p+1)(p+2)/2 * (r/r_max)^p
                  + p(p+2) * (r/r_max)^(p+1)
                  - p(p+1)/2 * (r/r_max)^(p+2)
    Returns 0 for r >= r_max.
    """

    def __init__(self, r_max: float, p: int = 6, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.r_max_val = r_max
        self.p_val = p
        self.r_max = tf.constant(r_max, dtype=dtype)
        self.p = tf.constant(p, dtype=dtype)

    def call(self, x: tf.Tensor) -> tf.Tensor:
        """x: [..., 1] -> [..., 1]"""
        x = tf.cast(x, self.dtype)
        r_over_r_max = x / self.r_max
        p = tf.cast(self.p, self.dtype)
        envelope = (
            1.0
            - ((p + 1.0) * (p + 2.0) / 2.0) * tf.pow(r_over_r_max, p)
            + p * (p + 2.0) * tf.pow(r_over_r_max, p + 1.0)
            - (p * (p + 1.0) / 2.0) * tf.pow(r_over_r_max, p + 2.0)
        )
        return envelope * tf.cast(x < self.r_max, self.dtype)


class E3nnFullyConnectedNet(tf.Module):
    """TensorFlow reimplementation of e3nn.nn.FullyConnectedNet.

    Uses tf.Module instead of tf.keras.layers.Layer to avoid Keras 3
    variable management issues with dynamic shapes.

    Key details from e3nn's _Layer:
    - With activation: w_eff = weight / sqrt(h_in * var_in), x = act(x @ w_eff) * sqrt(var_out)
    - Without activation (last layer): w_eff = weight / sqrt(h_in * var_in / var_out), x = x @ w_eff
    - Default: variance_in=1, variance_out=1
    - Last layer has no activation (out_act=False by default)
    """

    def __init__(
        self,
        hs: List[int],
        activation: str = "silu",
        variance_in: float = 1.0,
        variance_out: float = 1.0,
        dtype=tf.float64,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.hs = list(hs)
        self.variance_in = variance_in
        self.variance_out = variance_out
        self.dtype = dtype

        if activation == "silu":
            self.act_fn = tf.nn.silu
            # e3nn normalizes activation by moment(f, 2)^(-0.5)
            # For silu: normalize2mom_cst ≈ 1.6792
            self.act_normalize_cst = 1.6791767923989418
        elif activation == "tanh":
            self.act_fn = tf.tanh
            # For tanh: normalize2mom_cst ≈ 1.1376
            self.act_normalize_cst = 1.1376313411843786
        elif activation is None or activation == "none":
            self.act_fn = None
            self.act_normalize_cst = 1.0
        else:
            raise ValueError(f"Unsupported activation: {activation}")

        # Build layers (weights stored as tf.Variables)
        self.layer_weights = []
        self.layer_h_in = []
        self.layer_h_out = []
        self.layer_var_in = []
        self.layer_var_out = []
        self.layer_has_act = []

        var_in = variance_in
        for i, (h1, h2) in enumerate(zip(self.hs, self.hs[1:])):
            if i == len(self.hs) - 2:
                # Last layer
                var_out = variance_out
                has_act = False  # out_act=False by default
            else:
                var_out = 1.0
                has_act = True

            # Weight shape: (h_in, h_out) matching e3nn's convention
            w = tf.Variable(
                initial_value=tf.zeros((h1, h2), dtype=dtype),
                name=f"layer{i}_weight",
                dtype=dtype,
                trainable=True,
            )

            self.layer_weights.append(w)
            self.layer_h_in.append(h1)
            self.layer_h_out.append(h2)
            self.layer_var_in.append(var_in)
            self.layer_var_out.append(var_out)
            self.layer_has_act.append(has_act)

            var_in = var_out

    def set_weights_from_numpy(self, weights_list):
        """Set layer weights from numpy arrays (from PT reference).

        weights_list: list of (weight_array, h_in, h_out, var_in, var_out, has_act) tuples
        """
        for i, (w, h_in, h_out, var_in, var_out, has_act) in enumerate(weights_list):
            self.layer_weights[i].assign(tf.constant(w, dtype=self.dtype))
            self.layer_h_in[i] = h_in
            self.layer_h_out[i] = h_out
            self.layer_var_in[i] = var_in
            self.layer_var_out[i] = var_out
            self.layer_has_act[i] = has_act

    def __call__(self, x: tf.Tensor) -> tf.Tensor:
        """x: [..., hs[0]] -> [..., hs[-1]]"""
        x = tf.cast(x, self.dtype)

        for i in range(len(self.layer_weights)):
            w = self.layer_weights[i]
            h_in = self.layer_h_in[i]
            var_in = self.layer_var_in[i]
            var_out = self.layer_var_out[i]
            has_act = self.layer_has_act[i]

            if has_act:
                # w_eff = weight / sqrt(h_in * var_in)
                w_eff = w / tf.cast(tf.sqrt(tf.cast(h_in * var_in, self.dtype)), self.dtype)
                x = x @ w_eff
                x = self.act_fn(x) * tf.cast(self.act_normalize_cst, self.dtype)
                x = x * tf.cast(tf.sqrt(tf.cast(var_out, self.dtype)), self.dtype)
            else:
                # w_eff = weight / sqrt(h_in * var_in / var_out)
                w_eff = w / tf.cast(tf.sqrt(tf.cast(h_in * var_in / var_out, self.dtype)), self.dtype)
                x = x @ w_eff

        return x
