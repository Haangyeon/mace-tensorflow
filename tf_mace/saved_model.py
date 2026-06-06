"""
MACE SavedModel Export Module
==============================

Wraps MACEEnergyModel into a tf.Module with tf.function-decorated methods
for SavedModel export. Supports inference-only usage with dynamic shapes.

Methods:
  - predict_energy: positions → energy
  - predict_forces: positions → energy, forces
  - predict_stress: positions + cell/shifts → energy, forces, stress, virials

Usage:
    from tf_mace.model import MACEEnergyModel
    from tf_mace.saved_model import MACEInferenceModule

    model = MACEEnergyModel(...)
    # ... load weights ...
    module = MACEInferenceModule(model)
    tf.saved_model.save(module, export_dir)
"""

import tensorflow as tf
import numpy as np
from typing import Optional


class MACEInferenceModule(tf.Module):
    """Inference-only wrapper for MACEEnergyModel with SavedModel-compatible signatures.

    All methods accept flat tensor inputs (not dicts) for tf.function compatibility.
    Dynamic shapes are supported (None for n_atoms, n_edges dimensions).
    """

    def __init__(self, model: tf.keras.layers.Layer, name='mace_inference'):
        super().__init__(name=name)
        self.model = model

    @tf.function(input_signature=[
        tf.TensorSpec([None, 3], dtype=tf.float64),    # positions
        tf.TensorSpec([2, None], dtype=tf.int32),       # edge_index
        tf.TensorSpec([None, None], dtype=tf.float64),  # node_attrs
        tf.TensorSpec([None], dtype=tf.int32),           # batch
    ])
    def predict_energy(self, positions, edge_index, node_attrs, batch):
        """Energy-only inference: positions → total_energy."""
        inputs = {
            'positions': positions,
            'edge_index': edge_index,
            'node_attrs': node_attrs,
            'batch': batch,
        }
        result = self.model(inputs, compute_force=False, compute_stress=False)
        return result['energy']

    @tf.function(input_signature=[
        tf.TensorSpec([None, 3], dtype=tf.float64),    # positions
        tf.TensorSpec([2, None], dtype=tf.int32),       # edge_index
        tf.TensorSpec([None, None], dtype=tf.float64),  # node_attrs
        tf.TensorSpec([None], dtype=tf.int32),           # batch
    ])
    def predict_forces(self, positions, edge_index, node_attrs, batch):
        """Energy + forces inference: positions → (energy, forces)."""
        inputs = {
            'positions': positions,
            'edge_index': edge_index,
            'node_attrs': node_attrs,
            'batch': batch,
        }
        result = self.model(inputs, compute_force=True, compute_stress=False)
        return result['energy'], result['forces']

    @tf.function(input_signature=[
        tf.TensorSpec([None, 3], dtype=tf.float64),    # positions
        tf.TensorSpec([2, None], dtype=tf.int32),       # edge_index
        tf.TensorSpec([None, None], dtype=tf.float64),  # node_attrs
        tf.TensorSpec([None], dtype=tf.int32),           # batch
        tf.TensorSpec([None, 3], dtype=tf.float64),    # shifts (unit_shifts)
        tf.TensorSpec([None, 3, 3], dtype=tf.float64), # cell
    ])
    def predict_stress(self, positions, edge_index, node_attrs, batch,
                       shifts, cell):
        """Energy + forces + stress + virials inference for periodic systems."""
        inputs = {
            'positions': positions,
            'edge_index': edge_index,
            'node_attrs': node_attrs,
            'batch': batch,
            'shifts': shifts,
            'cell': cell,
        }
        result = self.model(inputs, compute_force=True, compute_stress=True)
        return (result['energy'], result['forces'],
                result['stress'], result['virials'])


def save_mace_model(model, export_dir, include_stress=True):
    """Save MACEEnergyModel as a TensorFlow SavedModel.

    Args:
        model: MACEEnergyModel with weights loaded
        export_dir: Directory to save the SavedModel
        include_stress: Whether to include stress prediction signature
    """
    module = MACEInferenceModule(model)

    # Warm up: run once to build tf.function traces
    n_atoms = 4
    n_edges = 6
    num_elements = int(model.num_elements)
    dummy = {
        'positions': tf.zeros((n_atoms, 3), dtype=tf.float64),
        'edge_index': tf.zeros((2, n_edges), dtype=tf.int32),
        'node_attrs': tf.zeros((n_atoms, num_elements), dtype=tf.float64),
        'batch': tf.zeros((n_atoms,), dtype=tf.int32),
    }

    # Trace energy-only
    module.predict_energy(
        dummy['positions'], dummy['edge_index'],
        dummy['node_attrs'], dummy['batch']
    )

    # Trace energy+forces
    module.predict_forces(
        dummy['positions'], dummy['edge_index'],
        dummy['node_attrs'], dummy['batch']
    )

    # Trace energy+forces+stress
    if include_stress:
        dummy['shifts'] = tf.zeros((n_edges, 3), dtype=tf.float64)
        dummy['cell'] = tf.zeros((1, 3, 3), dtype=tf.float64)
        module.predict_stress(
            dummy['positions'], dummy['edge_index'],
            dummy['node_attrs'], dummy['batch'],
            dummy['shifts'], dummy['cell']
        )

    tf.saved_model.save(module, export_dir)
    print(f"SavedModel exported to: {export_dir}")
