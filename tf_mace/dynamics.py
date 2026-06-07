"""
MACE Molecular Dynamics Utilities
===================================

Minimal MD utilities for running dynamics with a MACE model.
Provides velocity Verlet integration and basic MD loop.

This is NOT a full MD engine — for production MD, use ASE or LAMMPS
with the MACE potential. This module provides a minimal sanity check
that the model can be used in an MD-like loop without numerical issues.
"""

import tensorflow as tf
import numpy as np
from typing import Dict, Optional, Tuple


def velocity_verlet_step(
    positions: np.ndarray,
    velocities: np.ndarray,
    forces: np.ndarray,
    masses: np.ndarray,
    dt: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """One step of velocity Verlet integration.

    Args:
        positions: (N, 3) atomic positions in Angstrom.
        velocities: (N, 3) atomic velocities in Angstrom/fs.
        forces: (N, 3) atomic forces in eV/Angstrom.
        masses: (N,) atomic masses in amu.
        dt: Time step in fs.

    Returns:
        new_positions: (N, 3) updated positions.
        new_velocities: (N, 3) updated velocities.
    """
    # Acceleration: a = F/m (convert mass from amu to eV*fs^2/Angstrom^2)
    # 1 amu = 1.03642695e-4 eV*fs^2/Angstrom^2
    amu_to_evfs2A2 = 1.03642695e-4
    acc = forces / (masses[:, np.newaxis] * amu_to_evfs2A2)

    # Half-step velocity
    vel_half = velocities + 0.5 * dt * acc

    # Full-step position
    new_positions = positions + dt * vel_half

    return new_positions, vel_half


def complete_velocity_verlet(
    vel_half: np.ndarray,
    new_forces: np.ndarray,
    masses: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Complete the velocity Verlet step with new forces.

    Args:
        vel_half: (N, 3) half-step velocities from velocity_verlet_step.
        new_forces: (N, 3) forces at new positions.
        masses: (N,) atomic masses in amu.
        dt: Time step in fs.

    Returns:
        new_velocities: (N, 3) full-step velocities.
    """
    amu_to_evfs2A2 = 1.03642695e-4
    new_acc = new_forces / (masses[:, np.newaxis] * amu_to_evfs2A2)
    new_velocities = vel_half + 0.5 * dt * new_acc
    return new_velocities


def run_md_steps(
    model,
    inputs: Dict[str, tf.Tensor],
    masses: np.ndarray,
    dt: float = 1.0,
    n_steps: int = 10,
    compute_stress: bool = False,
) -> Dict[str, list]:
    """Run a minimal MD loop for sanity checking.

    Args:
        model: MACEEnergyModel instance.
        inputs: Initial inputs dict (positions, edge_index, etc.).
        masses: (N,) atomic masses in amu.
        dt: Time step in fs.
        n_steps: Number of MD steps.
        compute_stress: Whether to compute stress (for PBC systems).

    Returns:
        Dict with lists of: energies, positions, forces, (stresses)
    """
    positions_np = inputs['positions'].numpy().copy()
    velocities = np.zeros_like(positions_np)

    trajectory = {
        'energies': [],
        'positions': [],
        'forces': [],
    }
    if compute_stress:
        trajectory['stresses'] = []

    for step in range(n_steps):
        # Build inputs for current positions
        step_inputs = dict(inputs)
        step_inputs['positions'] = tf.constant(positions_np, dtype=tf.float64)

        # Compute forces
        result = model(step_inputs, compute_force=True, compute_stress=compute_stress)
        forces = result['forces'].numpy()
        energy = result['energy'].numpy()

        trajectory['energies'].append(energy)
        trajectory['positions'].append(positions_np.copy())
        trajectory['forces'].append(forces)
        if compute_stress and 'stress' in result:
            trajectory['stresses'].append(result['stress'].numpy())

        # Velocity Verlet step
        new_positions, vel_half = velocity_verlet_step(
            positions_np, velocities, forces, masses, dt
        )

        # Compute forces at new positions
        step_inputs['positions'] = tf.constant(new_positions, dtype=tf.float64)
        new_result = model(step_inputs, compute_force=True, compute_stress=False)
        new_forces = new_result['forces'].numpy()

        # Complete velocity step
        velocities = complete_velocity_verlet(vel_half, new_forces, masses, dt)
        positions_np = new_positions

    return trajectory
