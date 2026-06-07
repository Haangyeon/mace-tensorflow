"""
MACE Stress Computation Utilities
==================================

Standalone functions for computing stress and virials from a MACE model.

The core stress computation is integrated into MACEEnergyModel's
_forward_with_derivatives method. This module provides convenience
wrappers for computing stress independently.

Stress Convention (matching PyTorch MACE):
  - Virial = -dE/d(displacement), where displacement is the symmetric strain tensor
  - Stress = -Virial / Volume
  - Strain approach: r_new = r + r @ eps, h_new = h + h @ eps
  - eps = 0.5 * (D + D^T) where D is the displacement tensor
"""

import tensorflow as tf
from typing import Dict, Optional


def compute_stress(
    model,
    inputs: Dict[str, tf.Tensor],
) -> Dict[str, tf.Tensor]:
    """Compute energy, forces, and stress for a periodic system.

    Args:
        model: MACEEnergyModel instance.
        inputs: Dict with keys:
            - positions: (N, 3) float64
            - edge_index: (2, E) int32
            - node_attrs: (N, num_elements) float64
            - batch: (N,) int32
            - shifts: (E, 3) float64 — unit_shifts (integer shift vectors)
            - cell: (3, 3) or (n_graphs, 3, 3) float64

    Returns:
        Dict with keys: energy, forces, stress, virials, atomic_energies
    """
    result = model(inputs, compute_force=True, compute_stress=True)
    return result


def compute_virials(
    model,
    inputs: Dict[str, tf.Tensor],
) -> tf.Tensor:
    """Compute virials only for a periodic system.

    Returns:
        Virials tensor of shape (n_graphs, 3, 3).
    """
    result = model(inputs, compute_force=False, compute_stress=True)
    return result['virials']


def stress_from_virials(
    virials: tf.Tensor,
    cell: tf.Tensor,
) -> tf.Tensor:
    """Convert virials to stress tensor.

    Args:
        virials: (n_graphs, 3, 3) float64
        cell: (n_graphs, 3, 3) float64

    Returns:
        Stress tensor of shape (n_graphs, 3, 3).
        Convention: stress = -virials / volume
    """
    volume = tf.abs(tf.linalg.det(cell))
    stress = -virials / tf.maximum(volume[:, tf.newaxis, tf.newaxis], 1e-30)
    return stress
