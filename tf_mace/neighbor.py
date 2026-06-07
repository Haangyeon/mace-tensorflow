"""
Neighbor List Builder for MACE
===============================

Builds edge_index and shifts from atomic positions, cell, and PBC flags.
Supports both periodic and non-periodic systems, and batched graphs.

Usage:
    from tf_mace.neighbor import build_neighbor_list
    edge_index, shifts = build_neighbor_list(positions, r_max, cell, pbc, batch)
"""

import numpy as np
from typing import Optional, Tuple


def build_neighbor_list(
    positions: np.ndarray,
    r_max: float,
    cell: Optional[np.ndarray] = None,
    pbc: bool = False,
    batch: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Build edge_index and unit_shifts from positions.

    Args:
        positions: (n_atoms, 3) atomic positions
        r_max: cutoff radius
        cell: (3, 3) or (n_graphs, 3, 3) cell vectors (for PBC)
        pbc: whether to apply periodic boundary conditions
        batch: (n_atoms,) graph assignment for each atom

    Returns:
        edge_index: (2, n_edges) sender/receiver pairs
        shifts: (n_edges, 3) unit shift vectors (integer for PBC, zero otherwise)
    """
    n_atoms = len(positions)

    if batch is None:
        batch = np.zeros(n_atoms, dtype=np.int32)

    n_graphs = int(batch.max()) + 1

    all_edges = []
    all_shifts = []

    for g in range(n_graphs):
        mask = batch == g
        atom_indices = np.where(mask)[0]
        pos_g = positions[mask]

        if pbc and cell is not None:
            if cell.ndim == 2:
                cell_g = cell
            elif cell.ndim == 3:
                cell_g = cell[g]
            else:
                cell_g = cell

            inv_cell = np.linalg.inv(cell_g)
            n_g = len(atom_indices)

            for li in range(n_g):
                for lj in range(n_g):
                    i = atom_indices[li]
                    j = atom_indices[lj]
                    frac = inv_cell @ (pos_g[lj] - pos_g[li])

                    # Search periodic images
                    for sx in range(-2, 3):
                        for sy in range(-2, 3):
                            for sz in range(-2, 3):
                                shift = np.array([sx, sy, sz], dtype=np.float64)
                                frac_shifted = frac + shift
                                cart = cell_g @ frac_shifted
                                dist = np.linalg.norm(cart)
                                if dist < r_max and dist > 1e-8:
                                    all_edges.append([i, j])
                                    all_shifts.append(shift)
        else:
            # Non-periodic
            n_g = len(atom_indices)
            for li in range(n_g):
                for lj in range(n_g):
                    if li == lj:
                        continue
                    i = atom_indices[li]
                    j = atom_indices[lj]
                    dist = np.linalg.norm(pos_g[lj] - pos_g[li])
                    if dist < r_max:
                        all_edges.append([i, j])
                        all_shifts.append(np.zeros(3, dtype=np.float64))

    if len(all_edges) == 0:
        return (np.zeros((2, 0), dtype=np.int32),
                np.zeros((0, 3), dtype=np.float64))

    return (np.array(all_edges, dtype=np.int32).T,
            np.array(all_shifts, dtype=np.float64))
