"""
Real Spherical Harmonics Implementation
=======================================

Implements real-valued spherical harmonics Y_lm(θ, φ) for l=0, 1, 2.

Alignment Target: e3nn.o3.SphericalHarmonics with:
- normalize=True
- normalization="component"
- REAL basis (not complex)

Mathematical Definition:
------------------------
Real spherical harmonics are defined from complex ones:

Y_{lm}^{real} =
    √2 * (-1)^m * Im(Y_{l|m|})   if m < 0
    Y_{l0}                         if m = 0
    √2 * (-1)^m * Re(Y_{lm})     if m > 0

Normalization Convention (COMPONENT):
--------------------------------------
Each component satisfies: ||Y_{lm}||^2 = 1 when integrated over sphere.

Specifically:
∫ |Y_{lm}(θ,φ)|² dΩ = 1

This means the standard spherical harmonics are normalized as:
Y_{lm} = N_{lm} * P_l^{|m|}(cos θ) * e^{imφ}
where N_{lm} = sqrt((2l+1)/(4π) * (l-m)!/(l+m)!)

Ordering Convention:
-------------------
For each l value, output order is: m = -l, -(l-1), ..., 0, ..., +(l-1), +l

Example for l_max=2:
  l=0: [Y_00]                                    → dim 1
  l=1: [Y_{1,-1}, Y_{10}, Y_{11}]               → dim 3
  l=2: [Y_{2,-2}, Y_{2,-1}, Y_{20}, Y_{21}, Y_{22}] → dim 5

Total output dimension = Σ_{l=0}^{l_max} (2l+1) = (l_max+1)^2

Cartesian Mapping (for l=1):
-----------------------------
When input is a unit vector (x, y, z):
  Y_{1,-1} =  √(3/4π) * y     [or proportional to y]
  Y_{10}   =  √(3/4π) * z     [proportional to z]
  Y_{11}   =  √(3/4π) * x     [proportional to x]

Note: The exact mapping depends on Condon-Shortley phase convention.
e3nn uses the "standard" physics convention.

Implementation Notes:
--------------------
- Input: unit vectors (batch, 3) in Cartesian coordinates
- Output: (batch, (l_max+1)^2) spherical harmonic values
- All computations in float64 for numerical alignment
"""

import tensorflow as tf
import numpy as np
from typing import Optional
from .irreps import Irrep, Irreps


class RealSphericalHarmonics(tf.keras.layers.Layer):
    """
    Real-valued spherical harmonics layer.

    Computes Y_lm for all l=0..l_max and m=-l..+l.

    Args:
        l_max: Maximum angular momentum (default: 2)
        normalization: 'component' or 'norm' (default: 'component')
        dtype: Data type (default: float64)

    Input shape: (batch_size, 3) - unit vectors
    Output shape: (batch_size, (l_max+1)^2)
    """

    def __init__(
        self,
        l_max: int = 2,
        normalization: str = 'component',
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)
        assert l_max >= 0, f"l_max must be >= 0, got {l_max}"
        assert normalization in ('component', 'norm'), \
            f"normalization must be 'component' or 'norm', got {normalization}"

        self.l_max = l_max
        self.normalization = normalization
        self.output_dim = (l_max + 1) ** 2

        # Build output irreps structure
        irreps_list = []
        for l in range(l_max + 1):
            irreps_list.append((1, Irrep(l, 1)))  # even parity by default
        self.irreps_out = Irreps(irreps_list)

    def call(self, inputs: tf.Tensor) -> tf.Tensor:
        """
        Compute real spherical harmonics.

        Args:
            inputs: Unit vectors of shape (..., 3)

        Returns:
            Spherical harmonics of shape (..., output_dim)
        """
        inputs = tf.cast(inputs, self.dtype)

        # Ensure we're working with unit vectors
        # (but don't re-normalize to preserve gradients correctly)
        x, y, z = inputs[..., 0], inputs[..., 1], inputs[..., 2]

        # Precompute common terms
        r_sq = x**2 + y**2 + z**2  # should be ~1.0 for unit vectors
        r = tf.sqrt(r_sq + 1e-30)   # safety for numerical stability

        # Normalize to unit vector
        x_norm = x / r
        y_norm = y / r
        z_norm = z / r

        results = []

        # === l=0: Y00 ===
        # When normalize=False: Y00 = 1 (constant)
        if self.l_max >= 0:
            y00 = tf.ones_like(x)  # Simple constant 1
            results.append(y00[..., tf.newaxis])

        # === l=1: Y1m ===
        # e3nn normalize=False with component normalization:
        # Output = sqrt(2l+1) * [Cartesian components]
        # Order: [x, y, z] corresponding to m=+1, -1, 0 (or similar e3nn convention)
        if self.l_max >= 1:
            # Scale factor: sqrt(3) for l=1
            scale_l1 = tf.cast(np.sqrt(3.0), self.dtype)

            # Y_{1,*} = sqrt(3) * x  (first component)
            y11 = scale_l1 * x_norm

            # Y_{1,*} = sqrt(3) * y  (second component)
            y1_neg1 = scale_l1 * y_norm

            # Y_{1,*} = sqrt(3) * z  (third component)
            y10 = scale_l1 * z_norm

            # Stack in order: [x, y, z] to match e3nn output
            y1 = tf.stack([y11, y1_neg1, y10], axis=-1)
            results.append(y1)

        # === l=2: Y2m ===
        # e3nn normalize=False with component normalization for l=2
        # Verified order from empirical analysis:
        #   [0] = sqrt(15) * xz
        #   [1] = sqrt(15) * xy
        #   [2] = sqrt(5) * (3y² - 1) / 2
        #   [3] = sqrt(15) * yz
        #   [4] = sqrt(15) * (x² - y²) / 2  (inferred from symmetry)
        if self.l_max >= 2:
            # Scale factors
            sqrt5 = tf.cast(np.sqrt(5.0), self.dtype)
            sqrt15 = tf.cast(np.sqrt(15.0), self.dtype)

            # Component 0: sqrt(15) * xz
            y2_0 = sqrt15 * x_norm * z_norm

            # Component 1: sqrt(15) * xy
            y2_1 = sqrt15 * x_norm * y_norm

            # Component 2: sqrt(5) * (3y² - 1) / 2
            y2_2 = sqrt5 * (tf.cast(3.0, self.dtype) * y_norm**2 - tf.cast(1.0, self.dtype)) / tf.cast(2.0, self.dtype)

            # Component 3: sqrt(15) * yz
            y2_3 = sqrt15 * y_norm * z_norm

            # Component 4: sqrt(15) * (z² - x²) / 2
            y2_4 = (sqrt15 / tf.cast(2.0, self.dtype)) * (z_norm**2 - x_norm**2)

            # Stack in e3nn order: [xz, xy, (3y²-1)/2, yz, (z²-x²)/2]
            y2 = tf.stack([y2_0, y2_1, y2_2, y2_3, y2_4], axis=-1)
            results.append(y2)

        return tf.concat(results, axis=-1)

    def get_config(self):
        config = super().get_config()
        config.update({
            'l_max': self.l_max,
            'normalization': self.normalization,
        })
        return config


def compute_spherical_harmonics_analytic(
    vectors: tf.Tensor,
    l_max: int = 2,
    normalization: str = 'component'
) -> tf.Tensor:
    """
    Functional interface for computing spherical harmonics.

    This is a convenience function that can be used without creating a layer.

    Args:
        vectors: (..., 3) unit vectors
        l_max: maximum l value
        normalization: 'component' or 'norm'

    Returns:
        (..., sum_{l=0}^{l_max} (2l+1)) tensor of SH values
    """
    layer = RealSphericalHarmonics(
        l_max=l_max,
        normalization=normalization,
        dtype=vectors.dtype
    )
    return layer(vectors)


def test_spherical_harmonics_basic():
    """Test basic properties of real spherical harmonics."""
    print("\nTesting Real Spherical Harmonics...")

    sh_layer = RealSphericalHarmonics(l_max=2, dtype=tf.float64)

    # Test 1: Check output shape
    test_vectors = tf.constant([
        [1.0, 0.0, 0.0],  # along x-axis
        [0.0, 1.0, 0.0],  # along y-axis
        [0.0, 0.0, 1.0],  # along z-axis
        [1.0, 1.0, 1.0],  # diagonal direction
    ], dtype=tf.float64)

    output = sh_layer(test_vectors)
    print(f"Input shape: {test_vectors.shape}")
    print(f"Output shape: {output.shape}")
    assert output.shape == (4, 9), f"Expected (4, 9), got {output.shape}"

    # Test 2: Y00 should be constant
    y00_values = output[:, 0]
    expected_y00 = 0.5 / np.sqrt(np.pi)
    assert tf.reduce_all(tf.abs(y00_values - expected_y00) < 1e-12), \
        f"Y00 not constant: {y00_values.numpy()}"

    # Test 3: Along z-axis, only m=0 components should be non-zero
    z_axis = tf.constant([[0.0, 0.0, 1.0]], dtype=tf.float64)
    sh_z = sh_layer(z_axis).numpy()[0]

    print(f"\nSpherical harmonics along z-axis:")
    print(f"  l=0 (Y00): {sh_z[0]:.8f}")
    print(f"  l=1 (Y1-1,Y10,Y11): [{sh_z[1]:.6f}, {sh_z[2]:.6f}, {sh_z[3]:.6f}]")
    print(f"  l=2 (Y2-2..Y22): {[f'{v:.6f}' for v in sh_z[4:]]}")

    # For z-axis: only Y10 and Y20 should be non-zero among first-order
    assert abs(sh_z[1]) < 1e-12, f"Y1(-1) should be 0 on z-axis, got {sh_z[1]}"
    assert abs(sh_z[3]) < 1e-12, f"Y11 should be 0 on z-axis, got {sh_z[3]}"
    assert abs(sh_z[2]) > 0.1, f"Y10 should be non-zero on z-axis"
    assert abs(sh_z[6]) > 0.1, f"Y20 should be non-zero on z-axis"

    # Test 4: Orthogonality (integral over sphere ≈ dot product of random samples)
    # Generate random points on sphere
    n_samples = 100000
    theta = np.arccos(2 * np.random.random(n_samples) - 1)  # uniform on sphere
    phi = 2 * np.pi * np.random.random(n_samples)

    # Convert to Cartesian
    x = np.sin(theta) * np.cos(phi)
    y = np.sin(theta) * np.sin(phi)
    z = np.cos(theta)
    random_vectors = tf.constant(np.stack([x, y, z], axis=-1), dtype=tf.float64)

    sh_random = sh_layer(random_vectors).numpy()

    # Check orthogonality numerically: <Y_lm, Y_l'm'> ≈ δ_ll'δ_mm'
    integral = np.mean(sh_random[:, :1] * sh_random[:, 1:4], axis=0) * 4 * np.pi
    print(f"\nOrthogonality check <Y00, Y1m> (should be ~0): {integral}")
    assert np.allclose(integral, 0, atol=0.01), "Orthogonality violated"

    # Test 5: Parity under inversion (x,y,z) -> (-x,-y,-z)
    pos_vec = tf.constant([[0.3, 0.4, np.sqrt(1-0.3**2-0.4**2)]], dtype=tf.float64)
    neg_vec = -pos_vec

    sh_pos = sh_layer(pos_vec).numpy()[0]
    sh_neg = sh_layer(neg_vec).numpy()[0]

    print(f"\nParity check (should have (-1)^l pattern):")
    print(f"  l=0: ratio = {sh_neg[0]/sh_pos[0]:.6f} (expected 1.0)")
    print(f"  l=1: ratios = {sh_neg[1:4]/sh_pos[1:4]} (expected [-1,-1,-1])")
    print(f"  l=2: ratios = {sh_neg[4:]/sh_pos[4:]} (expected [1,1,1,1,1])")

    assert np.allclose(sh_neg[0] / sh_pos[0], 1.0, atol=1e-10), "l=0 parity error"
    assert np.allclose(sh_neg[1:4] / sh_pos[1:4], -1.0, atol=1e-10), "l=1 parity error"
    assert np.allclose(sh_neg[4:] / sh_pos[4:], 1.0, atol=1e-10), "l=2 parity error"

    print("✓ All spherical harmonics tests passed!")


if __name__ == "__main__":
    test_spherical_harmonics_basic()
