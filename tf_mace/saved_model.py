"""
MACE SavedModel Export Module
==============================

Wraps MACEEnergyModel into a tf.Module with tf.function-decorated methods
for SavedModel export. Supports inference-only usage with dynamic shapes.

Methods:
  - predict_energy: positions → energy
  - predict_forces: positions → energy, forces
  - predict_stress: positions + cell/shifts → energy, forces, stress, virials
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
        self._dtype = model.dtype

        # Build input signatures based on model dtype
        dt = self._dtype
        self._energy_sig = [
            tf.TensorSpec([None, 3], dtype=dt),     # positions
            tf.TensorSpec([2, None], dtype=tf.int32), # edge_index
            tf.TensorSpec([None, None], dtype=dt),   # node_attrs
            tf.TensorSpec([None], dtype=tf.int32),    # batch
        ]
        self._forces_sig = list(self._energy_sig)
        self._stress_sig = list(self._energy_sig) + [
            tf.TensorSpec([None, 3], dtype=dt),      # shifts
            tf.TensorSpec([None, 3, 3], dtype=dt),   # cell
        ]

    @tf.function(input_signature=None)  # set dynamically
    def predict_energy(self, positions, edge_index, node_attrs, batch):
        """Energy-only inference: positions → total_energy."""
        inputs = {
            'positions': positions,
            'edge_index': edge_index,
            'node_attrs': node_attrs,
            'batch': batch,
        }
        result = self.model(inputs, compute_force=False, compute_stress=False,
                            forward_mode='inference')
        return result['energy']

    @tf.function(input_signature=None)
    def predict_forces(self, positions, edge_index, node_attrs, batch):
        """Energy + forces inference: positions → (energy, forces)."""
        inputs = {
            'positions': positions,
            'edge_index': edge_index,
            'node_attrs': node_attrs,
            'batch': batch,
        }
        result = self.model(inputs, compute_force=True, compute_stress=False,
                            forward_mode='inference')
        return result['energy'], result['forces']

    @tf.function(input_signature=None)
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
        result = self.model(inputs, compute_force=True, compute_stress=True,
                            forward_mode='inference')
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
    dtype = model.dtype

    # Override input signatures with correct dtype
    module.predict_energy = tf.function(
        module.predict_energy.python_function,
        input_signature=module._energy_sig,
    )
    module.predict_forces = tf.function(
        module.predict_forces.python_function,
        input_signature=module._forces_sig,
    )
    if include_stress:
        module.predict_stress = tf.function(
            module.predict_stress.python_function,
            input_signature=module._stress_sig,
        )

    # Warm up: run once to build tf.function traces
    n_atoms = 4
    n_edges = 6
    num_elements = int(model.num_elements)
    dummy = {
        'positions': tf.zeros((n_atoms, 3), dtype=dtype),
        'edge_index': tf.zeros((2, n_edges), dtype=tf.int32),
        'node_attrs': tf.zeros((n_atoms, num_elements), dtype=dtype),
        'batch': tf.zeros((n_atoms,), dtype=tf.int32),
    }

    module.predict_energy(
        dummy['positions'], dummy['edge_index'],
        dummy['node_attrs'], dummy['batch']
    )
    module.predict_forces(
        dummy['positions'], dummy['edge_index'],
        dummy['node_attrs'], dummy['batch']
    )

    if include_stress:
        dummy['shifts'] = tf.zeros((n_edges, 3), dtype=dtype)
        dummy['cell'] = tf.zeros((1, 3, 3), dtype=dtype)
        module.predict_stress(
            dummy['positions'], dummy['edge_index'],
            dummy['node_attrs'], dummy['batch'],
            dummy['shifts'], dummy['cell']
        )

    tf.saved_model.save(module, export_dir)
    print(f"SavedModel exported to: {export_dir}")
