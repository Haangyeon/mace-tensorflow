"""
Data I/O for MACE
==================

Reads molecular/crystal structures from extxyz files and converts
them to MACE-compatible input format.

Usage:
    from tf_mace.data import read_extxyz, structures_to_inputs
    structures = read_extxyz("data.xyz")
    inputs = structures_to_inputs(structures, r_max=5.0)
"""

import os
import numpy as np
from typing import Optional, List, Dict, Any, Tuple
from tf_mace.neighbor import build_neighbor_list


# Element symbol to atomic number mapping (no external dependency)
SYMBOL_TO_Z = {
    'H': 1, 'He': 2, 'Li': 3, 'Be': 4, 'B': 5, 'C': 6, 'N': 7, 'O': 8,
    'F': 9, 'Ne': 10, 'Na': 11, 'Mg': 12, 'Al': 13, 'Si': 14, 'P': 15,
    'S': 16, 'Cl': 17, 'Ar': 18, 'K': 19, 'Ca': 20, 'Sc': 21, 'Ti': 22,
    'V': 23, 'Cr': 24, 'Mn': 25, 'Fe': 26, 'Co': 27, 'Ni': 28, 'Cu': 29,
    'Zn': 30, 'Ga': 31, 'Ge': 32, 'As': 33, 'Se': 34, 'Br': 35, 'Kr': 36,
    'Rb': 37, 'Sr': 38, 'Y': 39, 'Zr': 40, 'Nb': 41, 'Mo': 42, 'Tc': 43,
    'Ru': 44, 'Rh': 45, 'Pd': 46, 'Ag': 47, 'Cd': 48, 'In': 49, 'Sn': 50,
    'I': 53, 'Xe': 54, 'Cs': 55, 'Ba': 56, 'La': 57, 'Ce': 58, 'Pt': 78,
    'Au': 79, 'Hg': 80, 'Pb': 82, 'Bi': 83, 'U': 92,
}

# Element to index mapping (for models with limited element types)
ELEMENT_TO_INDEX = {
    1: 0,   # H
    6: 1,   # C
    7: 2,   # N
    8: 3,   # O
}

NUM_ELEMENTS_DEFAULT = len(ELEMENT_TO_INDEX)


def read_extxyz(filepath: str) -> List[Dict[str, Any]]:
    """Read structures from an extended XYZ file.

    Args:
        filepath: Path to .xyz or .extxyz file

    Returns:
        List of structure dicts with keys:
          - positions: (n_atoms, 3) float64
          - atomic_numbers: (n_atoms,) int
          - cell: (3, 3) float64 or None
          - pbc: bool
          - energy: float or None
          - forces: (n_atoms, 3) float64 or None
          - stress: (3, 3) float64 or None (Voigt: xx,yy,zz,yz,xz,xy)
    """
    structures = []

    with open(filepath, 'r') as f:
        lines = f.readlines()

    i = 0
    while i < len(lines):
        # Read number of atoms
        n_atoms = int(lines[i].strip())
        i += 1

        # Read info line
        info_line = lines[i].strip()
        i += 1

        # Parse info line for lattice, pbc, energy, etc.
        cell = None
        pbc = False
        energy = None
        stress = None

        # Parse key=value pairs
        for token in info_line.split():
            if '=' in token:
                key, val = token.split('=', 1)
                key = key.lower()
                if key == 'lattice':
                    vals = val.replace('"', '').split()
                    cell = np.array([float(v) for v in vals]).reshape(3, 3)
                elif key == 'pbc':
                    pbc = val.lower() in ('t', 'true', '1')
                elif key == 'energy':
                    energy = float(val)
                elif key == 'stress' or key == 'virial':
                    vals = val.replace('"', '').split()
                    stress_voigt = [float(v) for v in vals]
                    if len(stress_voigt) == 6:
                        # Voigt → 3x3
                        xx, yy, zz, yz, xz, xy = stress_voigt
                        stress = np.array([
                            [xx, xy, xz],
                            [xy, yy, yz],
                            [xz, yz, zz],
                        ])
                    elif len(stress_voigt) == 9:
                        stress = np.array(stress_voigt).reshape(3, 3)

        # Also check for Properties=... format
        if 'properties=' in info_line.lower():
            pass  # Will parse column names below

        # Read atom lines
        positions = []
        atomic_numbers = []
        forces = []

        for _ in range(n_atoms):
            parts = lines[i].split()
            i += 1

            # Element symbol or atomic number
            elem = parts[0]
            try:
                z = int(elem)
            except ValueError:
                z = SYMBOL_TO_Z.get(elem, 0)

            atomic_numbers.append(z)
            positions.append([float(parts[j]) for j in range(1, 4)])

            # Forces (columns 4-6 if present)
            if len(parts) >= 7:
                try:
                    forces.append([float(parts[j]) for j in range(4, 7)])
                except (ValueError, IndexError):
                    forces = None

        struct = {
            'positions': np.array(positions, dtype=np.float64),
            'atomic_numbers': np.array(atomic_numbers, dtype=np.int32),
            'cell': cell,
            'pbc': pbc,
            'energy': energy,
            'forces': np.array(forces, dtype=np.float64) if forces and len(forces) == n_atoms else None,
            'stress': stress,
        }
        structures.append(struct)

    return structures


def atomic_numbers_to_node_attrs(
    atomic_numbers: np.ndarray,
    num_elements: int = NUM_ELEMENTS_DEFAULT,
    element_map: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """Convert atomic numbers to one-hot node attributes.

    Args:
        atomic_numbers: (n_atoms,) integer atomic numbers
        num_elements: total number of element types
        element_map: optional mapping from atomic_number → index

    Returns:
        (n_atoms, num_elements) one-hot features
    """
    if element_map is None:
        element_map = ELEMENT_TO_INDEX

    n_atoms = len(atomic_numbers)
    node_attrs = np.zeros((n_atoms, num_elements), dtype=np.float64)

    for i, z in enumerate(atomic_numbers):
        if z in element_map:
            node_attrs[i, element_map[z]] = 1.0
        else:
            # Unknown element — map to last index or raise
            raise ValueError(f"Unknown atomic number {z}. Add to element_map.")

    return node_attrs


def structures_to_inputs(
    structures: List[Dict[str, Any]],
    r_max: float,
    num_elements: int = NUM_ELEMENTS_DEFAULT,
    element_map: Optional[Dict[int, int]] = None,
) -> List[Dict[str, Any]]:
    """Convert a list of structures to MACE input dicts.

    Args:
        structures: List of structure dicts from read_extxyz
        r_max: cutoff radius for neighbor list
        num_elements: number of element types
        element_map: atomic_number → index mapping

    Returns:
        List of input dicts with keys:
          positions, edge_index, node_attrs, batch, shifts, cell (optional)
    """
    import tensorflow as tf

    inputs_list = []

    for struct in structures:
        positions = struct['positions']
        atomic_numbers = struct['atomic_numbers']
        cell = struct.get('cell', None)
        pbc = struct.get('pbc', False)

        node_attrs = atomic_numbers_to_node_attrs(
            atomic_numbers, num_elements, element_map)

        batch = np.zeros(len(positions), dtype=np.int32)

        edge_index, shifts = build_neighbor_list(
            positions, r_max, cell=cell, pbc=pbc, batch=batch)

        inp = {
            'positions': tf.constant(positions, dtype=tf.float64),
            'edge_index': tf.constant(edge_index, dtype=tf.int32),
            'node_attrs': tf.constant(node_attrs, dtype=tf.float64),
            'batch': tf.constant(batch, dtype=tf.int32),
            'shifts': tf.constant(shifts, dtype=tf.float64),
        }

        if pbc and cell is not None:
            inp['cell'] = tf.constant(cell[np.newaxis], dtype=tf.float64)

        inputs_list.append(inp)

    return inputs_list


def batch_inputs(inputs_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Batch multiple input dicts into a single batch.

    Args:
        inputs_list: List of input dicts from structures_to_inputs

    Returns:
        Single batched input dict
    """
    import tensorflow as tf

    n_graphs = len(inputs_list)
    batched = {}

    # Concatenate per-atom tensors
    batched['positions'] = tf.concat(
        [inp['positions'] for inp in inputs_list], axis=0)
    batched['node_attrs'] = tf.concat(
        [inp['node_attrs'] for inp in inputs_list], axis=0)

    # Build batch assignment
    batch_parts = []
    for g, inp in enumerate(inputs_list):
        n = int(inp['positions'].shape[0])
        batch_parts.append(tf.fill([n], g))
    batched['batch'] = tf.concat(batch_parts, axis=0)

    # Offset edge_index for each graph
    offset = 0
    ei_parts = []
    for inp in inputs_list:
        ei = inp['edge_index'] + offset
        ei_parts.append(ei)
        offset += int(inp['positions'].shape[0])
    batched['edge_index'] = tf.concat(ei_parts, axis=1)

    # Concatenate shifts
    batched['shifts'] = tf.concat(
        [inp['shifts'] for inp in inputs_list], axis=0)

    # Cell: stack if all have cell
    has_cell = all('cell' in inp for inp in inputs_list)
    if has_cell:
        batched['cell'] = tf.concat(
            [inp['cell'] for inp in inputs_list], axis=0)

    return batched
