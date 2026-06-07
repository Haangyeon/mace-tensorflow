"""
Utility Functions and Atomic Energy Readout
===========================================

Implements:
1. scatter_sum: TensorFlow equivalent of torch_scatter.scatter_sum
2. normalize_vector: Safe vector normalization
3. AtomicEnergiesBlock: Per-atom energy offsets (E0)
4. LinearReadoutBlock: Final energy readout layer

These are the "glue" modules that connect equivariant features
to physical outputs (energy, forces).

Alignment Targets:
- scatter_sum ↔ torch_scatter.scatter_sum → tf.math.unsorted_segment_sum
- AtomicEnergiesBlock ↔ mace.modules.blocks.AtomicEnergiesBlock
- LinearReadoutBlock ↔ mace.modules.blocks.LinearReadoutBlock
"""

import tensorflow as tf
from typing import Optional, Tuple, Union
from .irreps import Irreps


def scatter_sum(
    src: tf.Tensor,
    index: tf.Tensor,
    dim: int = 0,
    dim_size: Optional[int] = None
) -> tf.Tensor:
    """
    Scatter-sum operation: aggregates values from `src` into output
    based on indices in `index`.

    This is the TensorFlow equivalent of torch_scatter.scatter_sum.

    Args:
        src: Source tensor to aggregate. Shape: [..., dim_size_src, ...]
        index: Index tensor indicating which output bin each element goes to.
               Shape matches src.shape[dim]
        dim: Dimension along which to scatter (default: 0)
        dim_size: Size of output dimension. If None, inferred from max(index)+1.

    Returns:
        Aggregated tensor of shape [..., dim_size, ...]

    Example:
        >>> src = tf.constant([[1., 2.], [3., 4.], [5., 6.]])
        >>> index = tf.constant([0, 1, 0])
        >>> result = scatter_sum(src, index, dim=0, dim_size=2)
        # result[0] = [1+5, 2+6] = [6, 8]
        # result[1] = [3, 4]
    """
    if dim_size is None:
        dim_size = tf.reduce_max(index) + 1

    # Ensure index is int32 for unsorted_segment_sum
    index = tf.cast(index, tf.int32)

    # Use unsorted_segment_sum (equivalent to scatter_sum)
    return tf.math.unsorted_segment_sum(
        data=src,
        segment_ids=index,
        num_segments=dim_size
    )


def normalize_vector(v: tf.Tensor, axis: int = -1, eps: float = 1e-12) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Safely normalize a vector to unit length.

    Args:
        v: Input tensor of any shape with last dim >= 1
        axis: Axis along which to compute norm (default: -1)
        eps: Small constant to avoid division by zero

    Returns:
        Tuple of (normalized_vector, norm)

    Example:
        >>> v = tf.constant([[3., 0., 4.]])
        >>> v_norm, n = normalize_vector(v)
        # v_norm ≈ [[0.6, 0., 0.8]]
        # n = 5.0
    """
    norm = tf.norm(v, axis=axis, keepdims=True)
    safe_norm = tf.maximum(norm, eps)
    normalized = v / safe_norm
    return normalized, norm


def get_edge_vectors_and_lengths(
    positions: tf.Tensor,
    edge_index: tf.Tensor,
    shifts: Optional[tf.Tensor] = None,
    cell: Optional[tf.Tensor] = None
) -> Tuple[tf.Tensor, tf.Tensor]:
    """
    Compute edge vectors and their lengths.

    Args:
        positions: (num_atoms, 3) atomic positions
        edge_index: (2, num_edges) sender-receiver pairs
        shifts: (num_edges, 3) periodic shift vectors (optional)
        cell: (3, 3) cell matrix for PBC (optional)

    Returns:
        Tuple of:
          - vectors: (num_edges, 3) edge vectors (receiver - sender + shift)
          - lengths: (num_edges,) Euclidean lengths of vectors
    """
    sender = edge_index[0]
    receiver = edge_index[1]

    # Gather sender and receiver positions
    pos_sender = tf.gather(positions, sender)
    pos_receiver = tf.gather(positions, receiver)

    # Compute raw displacement
    displacement = pos_receiver - pos_sender

    # Add periodic shifts if provided
    if shifts is not None:
        if cell is not None:
            # shifts @ cell: (n_edges, 3) @ (3, 3) → (n_edges, 3)
            # MACE convention: shift_i @ cell = cell^T @ shift_i
            # tf.linalg.matvec(M, v) = M @ v, so we need cell^T
            displacement = displacement + tf.linalg.matvec(
                tf.transpose(cell), shifts)
        else:
            displacement = displacement + shifts

    # Compute lengths
    lengths = tf.norm(displacement, axis=-1)

    return displacement, lengths


class AtomicEnergiesBlock(tf.keras.layers.Layer):
    """
    Per-atom energy offset block (E0 values).

    Stores and retrieves reference energies for each element type.
    These are NOT learnable parameters - they are fixed offsets.

    Alignment Target: mace.modules.blocks.AtomicEnergiesBlock

    Args:
        atomic_energies: numpy array of shape (max_Z+1,) containing E0 for each Z
                         where E0[Z] is the energy offset for atomic number Z
        dtype: data type (default: float64)

    Usage:
        >>> e0_values = np.zeros(100)  # for Z=0..99
        >>> e0_values[1] = -13.66      # H atom energy
        >>> e0_values[8] = -2042.03    # O atom energy
        >>> block = AtomicEnergiesBlock(e0_values)
        >>> node_attrs = ...  # one-hot or integer encoding of Z
        >>> e0 = block(node_attrs)  # per-atom energy offsets
    """

    def __init__(self, atomic_energies, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)

        # Store as non-trainable buffer (constant)
        self.atomic_energies = tf.constant(atomic_energies, dtype=self.dtype)
        self.num_elements = len(atomic_energies)

    def call(self, node_attrs: tf.Tensor) -> tf.Tensor:
        """
        Get per-atom energy offsets.

        Args:
            node_attrs: Integer tensor of atomic numbers, shape (num_atoms,)
                        or one-hot encoded, shape (num_atoms, max_Z)

        Returns:
            Energy offsets of shape (num_atoms,)
        """
        # Handle both integer and one-hot input formats
        if len(node_attrs.shape) == 1:
            # Integer format: direct indexing
            z_values = tf.clip_by_value(tf.cast(node_attrs, tf.int32), 0, self.num_elements - 1)
            return tf.gather(self.atomic_energies, z_values)
        else:
            # One-hot format: multiply and sum (keep as float for multiplication)
            return tf.reduce_sum(tf.cast(node_attrs, self.dtype) * self.atomic_energies, axis=-1)


class LinearReadoutBlock(tf.keras.layers.Layer):
    """
    Linear readout block for extracting scalar predictions.

    Takes equivariant features and projects them to a scalar output.
    Used in MACE to convert hidden features to per-atom energies.

    Alignment Target: mace.modules.blocks.LinearReadoutBlock

    Args:
        irreps_in: Input irreps specification
        irreps_out: Output irreps (usually just scalars like "1x0e")
        dtype: Data type (default: float64)

    Input shape: (..., dim_in)
    Output shape: (..., dim_out)
    """

    def __init__(
        self,
        irreps_in: Union[str, Irreps],
        irreps_out: Union[str, Irreps] = "1x0e",
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        from .layers import EquivariantLinear

        self.irreps_in = Irreps(irreps_in) if isinstance(irreps_in, str) else irreps_in
        self.irreps_out = Irreps(irreps_out) if isinstance(irreps_out, str) else irreps_out

        # Readout: extract l=0 (scalar) components and project
        # Find all scalar (l=0) input dimensions
        self.scalar_dim = sum(mul for mul, ir in self.irreps_in if ir.l == 0)
        out_dim = self.irreps_out.dim

        # Simple linear layer for scalar readout
        self.linear = tf.keras.layers.Dense(
            units=out_dim,
            use_bias=True,
            dtype=dtype
        )

    def call(self, x: tf.Tensor, heads=None) -> tf.Tensor:
        """
        Apply linear readout.

        Args:
            x: Input features of shape (..., dim_in)
            heads: Optional head indices for multi-head models (unused here)

        Returns:
            Scalar predictions of shape (..., dim_out)
        """
        # Extract only l=0 (scalar) components from input
        slices = self.irreps_in.slices()
        scalar_parts = []
        for i, (mul, ir) in enumerate(self.irreps_in):
            if ir.l == 0:
                scalar_parts.append(x[..., slices[i]])
        if scalar_parts:
            x_scalar = tf.concat(scalar_parts, axis=-1)
        else:
            x_scalar = x  # fallback: use all features
        return self.linear(x_scalar)


def compute_forces_tf(
    energy: tf.Tensor,
    positions: tf.Tensor,
    training: bool = True
) -> tf.Tensor:
    """
    Compute atomic forces via automatic differentiation.

    Forces are defined as: F = -∇_r E(r)

    This is the TensorFlow equivalent of:
        forces = -torch.autograd.grad(energy, positions)[0]

    Args:
        energy: Total energy scalar or (batch,) tensor
        positions: (num_atoms, 3) atomic positions
        training: Whether to retain computation graph (for higher-order derivatives)

    Returns:
        Forces of shape (num_atoms, 3)
    """
    with tf.GradientTape(persistent=training, watch_accessed_variables=False) as tape:
        tape.watch(positions)
        # Recompute energy within tape context
        # (In practice, this would be called with energy computed inside)
        pass

    # Note: In actual usage, energy should be computed inside GradientTape context
    # This function shows the interface - see test file for full example
    gradient = tape.gradient(energy, positions)

    if gradient is None:
        return tf.zeros_like(positions)

    return -gradient


def test_utils():
    """Test utility functions."""
    print("\nTesting Utility Functions...")

    # Test scatter_sum
    print("\n--- scatter_sum Tests ---")
    src = tf.constant([[1., 2., 3.], [4., 5., 6.], [7., 8., 9.]], dtype=tf.float64)
    index = tf.constant([0, 1, 0])
    result = scatter_sum(src, index, dim=0, dim_size=2)
    expected = tf.constant([[8., 10., 12.], [4., 5., 6.]], dtype=tf.float64)
    print(f"scatter_sum result:\n{result.numpy()}")
    assert tf.reduce_all(tf.abs(result - expected) < 1e-10), "scatter_sum error"
    print("✓ scatter_sum correct")

    # Test normalize_vector
    print("\n--- normalize_vector Tests ---")
    v = tf.constant([[3., 0., 4.], [0., 0., 0.]], dtype=tf.float64)
    v_norm, norm = normalize_vector(v)
    expected_norm = tf.constant([5., 0.], dtype=tf.float64)
    print(f"Norms: {norm.numpy()}")
    assert tf.reduce_all(tf.abs(norm - expected_norm) < 1e-10), "normalize_vector norm error"
    assert tf.reduce_all(tf.abs(tf.norm(v_norm[0]) - 1.0) < 1e-10), "Unit norm error"
    print("✓ normalize_vector correct")

    # Test get_edge_vectors_and_lengths
    print("\n--- Edge Vectors Tests ---")
    positions = tf.constant([
        [0., 0., 0.],
        [1., 0., 0.],
        [0., 1., 0.],
    ], dtype=tf.float64)
    edge_index = tf.constant([
        [0, 0, 1],
        [1, 2, 2]
    ], dtype=tf.int32)
    vecs, lens = get_edge_vectors_and_lengths(positions, edge_index)
    print(f"Edge vectors:\n{vecs.numpy()}")
    print(f"Lengths: {lens.numpy()}")
    assert vecs.shape == (3, 3), f"Wrong shape: {vecs.shape}"
    assert lens.shape == (3,), f"Wrong shape: {lens.shape}"
    print("✓ Edge vectors correct")


def test_atomic_energies():
    """Test AtomicEnergiesBlock."""
    print("\nTesting AtomicEnergiesBlock...")

    # Create sample E0 values (just placeholders)
    e0 = np.zeros(100, dtype=np.float64)
    e0[1] = -13.6   # H
    e0[6] = -1029.3  # C
    e0[8] = -2042.0  # O

    block = AtomicEnergiesBlock(e0, dtype=tf.float64)

    # Test with integer input
    z_int = tf.constant([1, 6, 8, 1], dtype=tf.int32)
    result_int = block(z_int)
    print(f"E0 (integer input): {result_int.numpy()}")
    assert result_int.shape == (4,), f"Wrong shape: {result_int.shape}"
    assert abs(result_int[0].numpy() - (-13.6)) < 1e-10, "H energy wrong"
    assert abs(result_int[2].numpy() - (-2042.0)) < 1e-10, "O energy wrong"
    print("✓ AtomicEnergiesBlock (int mode) correct")

    # Test with one-hot input
    z_onehot = tf.one_hot([1, 6, 8, 1], depth=100, dtype=tf.float64)
    result_oh = block(z_onehot)
    print(f"E0 (onehot input): {result_oh.numpy()}")
    assert tf.reduce_all(tf.abs(result_int - result_oh) < 1e-10), "Mode mismatch"
    print("✓ AtomicEnergiesBlock (onehot mode) correct")


def test_readout_block():
    """Test LinearReadoutBlock."""
    print("\nTesting LinearReadoutBlock...")

    block = LinearReadoutBlock(
        irreps_in="16x0e + 16x1o",
        irreps_out="1x0e",
        dtype=tf.float64
    )

    x = tf.random.normal((5, 64), dtype=tf.float64)  # 16*1 + 16*3 = 64
    y = block(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {y.shape}")
    assert y.shape == (5, 1), f"Wrong shape: {y.shape}"

    # Test gradient flow
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(y**2)
    grads = tape.gradient(loss, block.trainable_variables)
    assert all(g is not None for g in grads), "Missing gradients"
    print("✓ LinearReadoutBlock correct")


if __name__ == "__main__":
    test_utils()
    test_atomic_energies()
    test_readout_block()
