"""
Generate real extxyz test data and PyTorch MACE reference inference results for Milestone 10.

Creates 20 test structures (10 non-periodic molecules + 10 periodic crystals),
writes them as extxyz files, runs PyTorch MACE inference, and saves reference
results as .npz files.

Also creates 2 batch test files (batch_molecules, batch_crystals).

Must run in mace conda environment:
    conda run -n mace python tf_mace/gen_real_dataset.py
"""

import os
import sys
import numpy as np
import torch

# Patch for PyTorch 2.6+ weights_only issue
_orig_load = torch.load
def _patched_load(f, *args, **kwargs):
    if 'weights_only' not in kwargs:
        kwargs['weights_only'] = False
    return _orig_load(f, *args, **kwargs)
torch.load = _patched_load

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from e3nn import o3
from mace.modules.models import MACE
from mace.modules.blocks import RealAgnosticResidualInteractionBlock

OUTPUT_DIR = os.path.join(os.path.dirname(__file__), 'ref_data', 'real_dataset')
os.makedirs(OUTPUT_DIR, exist_ok=True)

SEED = 42

# Model configuration — matches gen_checkpoint_data.py
R_MAX = 5.0
NUM_BESSEL = 8
NUM_POLYNOMIAL_CUTOFF = 5
MAX_ELL = 2
NUM_INTERACTIONS = 2
HIDDEN_IRREPS_STR = '8x0e+8x1o+8x2e'
MLP_IRREPS_STR = '16x0e'
CORRELATION = [3, 3]
ATOMIC_NUMBERS = [1, 6, 8, 7]  # H, C, O, N
NUM_ELEMENTS = len(ATOMIC_NUMBERS)
AVG_NUM_NEIGHBORS = 8.0
RADIAL_MLP = [64, 64, 64]

# Element mapping: symbol -> (atomic_number, one-hot index)
ELEM_MAP = {
    'H': (1, 0),
    'C': (6, 1),
    'O': (8, 2),
    'N': (7, 3),
}


def create_model():
    """Create a MACE model with fixed seed (same as gen_checkpoint_data.py)."""
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    atomic_energies = np.array([0.0, -1.0, -2.0, -3.0], dtype=np.float64)

    model = MACE(
        r_max=R_MAX,
        num_bessel=NUM_BESSEL,
        num_polynomial_cutoff=NUM_POLYNOMIAL_CUTOFF,
        max_ell=MAX_ELL,
        interaction_cls=RealAgnosticResidualInteractionBlock,
        interaction_cls_first=RealAgnosticResidualInteractionBlock,
        num_interactions=NUM_INTERACTIONS,
        num_elements=NUM_ELEMENTS,
        hidden_irreps=o3.Irreps(HIDDEN_IRREPS_STR),
        MLP_irreps=o3.Irreps(MLP_IRREPS_STR),
        atomic_energies=atomic_energies,
        avg_num_neighbors=AVG_NUM_NEIGHBORS,
        atomic_numbers=ATOMIC_NUMBERS,
        correlation=CORRELATION,
        gate=None,
        radial_MLP=RADIAL_MLP,
        use_last_readout_only=False,
    ).double()

    return model


def make_node_attrs(symbols):
    """Convert list of element symbols to one-hot node_attrs array."""
    n = len(symbols)
    attrs = np.zeros((n, NUM_ELEMENTS), dtype=np.float64)
    for i, sym in enumerate(symbols):
        attrs[i, ELEM_MAP[sym][1]] = 1.0
    return attrs


def create_molecules():
    """Create 10 non-periodic molecule structures."""
    structures = []

    # mol_H2O: H2O molecule
    structures.append({
        'name': 'mol_H2O',
        'symbols': ['O', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_CH4: CH4 methane
    structures.append({
        'name': 'mol_CH4',
        'symbols': ['C', 'H', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_NH3: NH3 ammonia
    structures.append({
        'name': 'mol_NH3',
        'symbols': ['N', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.94, 0.0, -0.33],
            [-0.47, 0.81, -0.33],
            [-0.47, -0.81, -0.33],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_H2O2: H2O2 hydrogen peroxide
    structures.append({
        'name': 'mol_H2O2',
        'symbols': ['O', 'O', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.45, 0.0, 0.0],
            [-0.42, 0.85, 0.0],
            [1.87, 0.85, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_C2H4: C2H4 ethylene (6 atoms)
    structures.append({
        'name': 'mol_C2H4',
        'symbols': ['C', 'C', 'H', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.33, 0.0, 0.0],
            [-0.48, 0.93, 0.0],
            [-0.48, -0.93, 0.0],
            [1.81, 0.93, 0.0],
            [1.81, -0.93, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_HCN: HCN (3 atoms)
    structures.append({
        'name': 'mol_HCN',
        'symbols': ['H', 'C', 'N'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.06, 0.0, 0.0],
            [2.22, 0.0, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_CO2: CO2 (3 atoms)
    structures.append({
        'name': 'mol_CO2',
        'symbols': ['C', 'O', 'O'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.16, 0.0, 0.0],
            [-1.16, 0.0, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_N2: N2 (2 atoms)
    structures.append({
        'name': 'mol_N2',
        'symbols': ['N', 'N'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.10, 0.0, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_O2: O2 (2 atoms)
    structures.append({
        'name': 'mol_O2',
        'symbols': ['O', 'O'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.21, 0.0, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    # mol_CH3OH: CH3OH methanol (6 atoms)
    structures.append({
        'name': 'mol_CH3OH',
        'symbols': ['C', 'O', 'H', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.40, 0.0, 0.0],
            [-0.36, 0.93, 0.36],
            [-0.36, -0.93, 0.36],
            [-0.36, 0.0, -1.01],
            [1.78, 0.85, 0.0],
        ], dtype=np.float64),
        'cell': None,
        'pbc': False,
    })

    return structures


def create_crystals():
    """Create 10 periodic crystal structures."""
    structures = []

    # cry_C4: 4-atom cubic cell (C+O alternating)
    a = 3.5
    structures.append({
        'name': 'cry_C4',
        'symbols': ['C', 'O', 'C', 'O'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/2, a/2, 0.0],
            [a/2, 0.0, a/2],
            [0.0, a/2, a/2],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_H2: 2-atom H cell
    a = 3.0
    structures.append({
        'name': 'cry_H2',
        'symbols': ['H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/2, a/2, a/2],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_N2_cell: 2-atom N cell
    a = 3.5
    structures.append({
        'name': 'cry_N2_cell',
        'symbols': ['N', 'N'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/2, a/2, a/2],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_CO: 2-atom C+O cell
    a = 3.2
    structures.append({
        'name': 'cry_CO',
        'symbols': ['C', 'O'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/2, a/2, a/2],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_H2O_ice: 4-atom H2O ice-like cell
    a = 4.5
    structures.append({
        'name': 'cry_H2O_ice',
        'symbols': ['O', 'H', 'H', 'O'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.96, 0.0, 0.0],
            [-0.24, 0.93, 0.0],
            [a/2, a/2, a/2],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_CH4_cell: 5-atom CH4 in cubic cell
    a = 4.0
    structures.append({
        'name': 'cry_CH4_cell',
        'symbols': ['C', 'H', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.63, 0.63, 0.63],
            [-0.63, -0.63, 0.63],
            [-0.63, 0.63, -0.63],
            [0.63, -0.63, -0.63],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_NH3_cell: 4-atom NH3 cell
    a = 4.0
    structures.append({
        'name': 'cry_NH3_cell',
        'symbols': ['N', 'H', 'H', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [0.94, 0.0, -0.33],
            [-0.47, 0.81, -0.33],
            [-0.47, -0.81, -0.33],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_C2_cell: 4-atom C cell (diamond-like)
    a = 3.5
    structures.append({
        'name': 'cry_C2_cell',
        'symbols': ['C', 'C', 'C', 'C'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [a/4, a/4, a/4],
            [a/2, a/2, 0.0],
            [3*a/4, 3*a/4, a/4],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_mixed6: 6-atom mixed H/C/O/N cell
    a = 5.0
    structures.append({
        'name': 'cry_mixed6',
        'symbols': ['H', 'C', 'O', 'N', 'C', 'H'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.5, 0.0, 0.0],
            [0.0, 1.5, 0.0],
            [0.0, 0.0, 1.5],
            [1.5, 1.5, 0.0],
            [1.5, 0.0, 1.5],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    # cry_mixed8: 8-atom mixed cell
    a = 5.0
    structures.append({
        'name': 'cry_mixed8',
        'symbols': ['H', 'C', 'O', 'N', 'H', 'C', 'O', 'N'],
        'positions': np.array([
            [0.0, 0.0, 0.0],
            [1.2, 1.2, 0.0],
            [0.0, 1.2, 1.2],
            [1.2, 0.0, 1.2],
            [2.4, 0.0, 0.0],
            [0.0, 2.4, 0.0],
            [0.0, 0.0, 2.4],
            [2.4, 2.4, 2.4],
        ], dtype=np.float64),
        'cell': np.array([[a, 0, 0], [0, a, 0], [0, 0, a]], dtype=np.float64),
        'pbc': True,
    })

    return structures


def build_edge_index_np(positions, r_max, cell=None, pbc=False):
    """Build edge_index and unit_shifts in numpy."""
    n_atoms = len(positions)
    edges = []
    unit_shifts_list = []

    if pbc and cell is not None:
        inv_cell = np.linalg.inv(cell)
        for i in range(n_atoms):
            for j in range(n_atoms):
                frac = inv_cell @ (positions[j] - positions[i])
                for sx in range(-2, 3):
                    for sy in range(-2, 3):
                        for sz in range(-2, 3):
                            shift = np.array([sx, sy, sz], dtype=np.float64)
                            frac_shifted = frac + shift
                            cart_shifted = cell @ frac_shifted
                            dist = np.linalg.norm(cart_shifted)
                            if dist < r_max and dist > 1e-8:
                                edges.append([i, j])
                                unit_shifts_list.append(shift)
    else:
        for i in range(n_atoms):
            for j in range(n_atoms):
                if i == j:
                    continue
                dist = np.linalg.norm(positions[j] - positions[i])
                if dist < r_max:
                    edges.append([i, j])
                    unit_shifts_list.append(np.zeros(3, dtype=np.float64))

    if len(edges) == 0:
        return (np.zeros((2, 0), dtype=np.int64),
                np.zeros((0, 3), dtype=np.float64))

    return (np.array(edges, dtype=np.int64).T,
            np.array(unit_shifts_list, dtype=np.float64))


def run_inference(model, structure):
    """Run MACE inference on a structure, returning all outputs."""
    pos_np = structure['positions']
    na_np = structure['node_attrs']
    cell_np = structure.get('cell')
    pbc = structure.get('pbc', False)
    batch_np = structure.get('batch', np.zeros(len(pos_np), dtype=np.int32))

    edge_index_np, unit_shifts_np = build_edge_index_np(
        pos_np, model.r_max, cell=cell_np if pbc else None, pbc=pbc)

    pos_t = torch.tensor(pos_np, dtype=torch.float64, requires_grad=True)
    na_t = torch.tensor(na_np, dtype=torch.float64)
    ei_t = torch.tensor(edge_index_np, dtype=torch.int64)
    batch_t = torch.tensor(batch_np, dtype=torch.int64)
    unit_shifts_t = torch.tensor(unit_shifts_np, dtype=torch.float64)

    n_edges = edge_index_np.shape[1]

    # Compute ptr (graph pointers) from batch
    n_graphs = int(batch_np.max()) + 1
    ptr_list = [0]
    for g in range(1, n_graphs + 1):
        ptr_list.append(int(np.sum(batch_np < g)))
    ptr_t = torch.tensor(ptr_list, dtype=torch.int64)

    data = {
        'positions': pos_t,
        'node_attrs': na_t,
        'edge_index': ei_t,
        'batch': batch_t,
        'ptr': ptr_t,
        'cell': torch.zeros((n_graphs, 3, 3), dtype=torch.float64),
        'shifts': torch.zeros((n_edges, 3), dtype=torch.float64),
        'unit_shifts': unit_shifts_t,
    }

    if pbc and cell_np is not None:
        data['cell'] = torch.tensor(cell_np[np.newaxis], dtype=torch.float64)
        data['shifts'] = unit_shifts_t @ torch.tensor(cell_np, dtype=torch.float64)

    compute_stress = pbc
    output = model(data, compute_force=True, compute_stress=compute_stress)

    result = {
        'positions': pos_np,
        'edge_index': edge_index_np,
        'node_attrs': na_np,
        'batch': batch_np,
        'unit_shifts': unit_shifts_np,
        'energy': output['energy'].detach().numpy(),
        'forces': output['forces'].detach().numpy(),
        'node_energy': output['node_energy'].detach().numpy(),
    }

    if pbc and cell_np is not None:
        result['cell'] = cell_np
        result['shifts'] = unit_shifts_np
        if 'stress' in output:
            result['stress'] = output['stress'].detach().numpy()
        if 'virials' in output:
            result['virials'] = output['virials'].detach().numpy()

    return result


def write_extxyz(filepath, structure, energy=None, forces=None):
    """Write a single structure as extxyz file."""
    n_atoms = len(structure['positions'])
    symbols = structure['symbols']
    positions = structure['positions']
    pbc = structure.get('pbc', False)
    cell = structure.get('cell')

    lines = []
    lines.append(str(n_atoms))

    # Properties line
    if pbc and cell is not None:
        flat_cell = f"{cell[0,0]:.6f} {cell[0,1]:.6f} {cell[0,2]:.6f} " \
                    f"{cell[1,0]:.6f} {cell[1,1]:.6f} {cell[1,2]:.6f} " \
                    f"{cell[2,0]:.6f} {cell[2,1]:.6f} {cell[2,2]:.6f}"
        props = f'lattice="{flat_cell}" pbc=T'
    else:
        props = 'pbc=F'

    if energy is not None:
        props += f' energy={energy:.10f}'

    lines.append(props)

    # Atom lines
    for i in range(n_atoms):
        x, y, z = positions[i]
        line = f"{symbols[i]} {x:.6f} {y:.6f} {z:.6f}"
        if forces is not None:
            fx, fy, fz = forces[i]
            line += f" {fx:.10f} {fy:.10f} {fz:.10f}"
        lines.append(line)

    with open(filepath, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def create_batch_structures(molecules, crystals):
    """Create batch test structures."""
    batch_structures = []

    # batch_molecules: 5 non-periodic molecules with varying atom counts
    # Pick: mol_H2O(3), mol_CH4(5), mol_NH3(4), mol_C2H4(6), mol_CO2(3)
    mol_indices = [0, 1, 2, 4, 6]  # H2O, CH4, NH3, C2H4, CO2
    selected_mols = [molecules[i] for i in mol_indices]

    offset = 0.0
    all_positions = []
    all_node_attrs = []
    all_symbols = []
    batch_ids = []
    for g_idx, mol in enumerate(selected_mols):
        pos = mol['positions'].copy()
        pos += offset
        all_positions.append(pos)
        all_node_attrs.append(make_node_attrs(mol['symbols']))
        all_symbols.extend(mol['symbols'])
        batch_ids.extend([g_idx] * len(mol['symbols']))
        offset += 6.0  # large offset to avoid cross-graph edges

    batch_structures.append({
        'name': 'batch_molecules',
        'symbols': all_symbols,
        'positions': np.concatenate(all_positions, axis=0),
        'node_attrs': np.concatenate(all_node_attrs, axis=0),
        'cell': None,
        'pbc': False,
        'batch': np.array(batch_ids, dtype=np.int32),
    })

    # batch_crystals: 5 periodic crystals with varying atom counts
    # Pick: cry_C4(4), cry_H2(2), cry_CO(2), cry_CH4_cell(5), cry_mixed6(6)
    cry_indices = [0, 1, 3, 5, 8]  # C4, H2, CO, CH4_cell, mixed6
    selected_crys = [crystals[i] for i in cry_indices]

    all_positions = []
    all_node_attrs = []
    all_symbols = []
    batch_ids = []
    all_cells = []
    for g_idx, cry in enumerate(selected_crys):
        all_positions.append(cry['positions'])
        all_node_attrs.append(make_node_attrs(cry['symbols']))
        all_symbols.extend(cry['symbols'])
        batch_ids.extend([g_idx] * len(cry['symbols']))
        all_cells.append(cry['cell'])

    batch_structures.append({
        'name': 'batch_crystals',
        'symbols': all_symbols,
        'positions': np.concatenate(all_positions, axis=0),
        'node_attrs': np.concatenate(all_node_attrs, axis=0),
        'cell': None,  # handled specially in run_inference for batch
        'pbc': True,
        'batch': np.array(batch_ids, dtype=np.int32),
        'cells': all_cells,  # per-graph cells
    })

    return batch_structures


def run_batch_inference(model, structure):
    """Run MACE inference on a batch of periodic structures.
    Each graph in the batch has its own cell.
    """
    pos_np = structure['positions']
    na_np = structure['node_attrs']
    batch_np = structure['batch']
    cells = structure.get('cells', [])

    n_graphs = int(batch_np.max()) + 1

    # Build edge_index per graph, then concatenate
    all_edges = []
    all_shifts = []
    offset = 0
    for g in range(n_graphs):
        mask = batch_np == g
        g_positions = pos_np[mask]
        g_cell = cells[g] if g < len(cells) else None

        g_ei, g_us = build_edge_index_np(
            g_positions, model.r_max, cell=g_cell, pbc=True)

        if g_ei.shape[1] > 0:
            all_edges.append(g_ei + offset)
            all_shifts.append(g_us)
        offset += int(mask.sum())

    if len(all_edges) > 0:
        edge_index_np = np.concatenate(all_edges, axis=1)
        unit_shifts_np = np.concatenate(all_shifts, axis=0)
    else:
        edge_index_np = np.zeros((2, 0), dtype=np.int64)
        unit_shifts_np = np.zeros((0, 3), dtype=np.float64)

    n_edges = edge_index_np.shape[1]

    pos_t = torch.tensor(pos_np, dtype=torch.float64, requires_grad=True)
    na_t = torch.tensor(na_np, dtype=torch.float64)
    ei_t = torch.tensor(edge_index_np, dtype=torch.int64)
    batch_t = torch.tensor(batch_np, dtype=torch.int64)
    unit_shifts_t = torch.tensor(unit_shifts_np, dtype=torch.float64)

    # ptr
    ptr_list = [0]
    for g in range(1, n_graphs + 1):
        ptr_list.append(int(np.sum(batch_np < g)))
    ptr_t = torch.tensor(ptr_list, dtype=torch.int64)

    # Stack cells
    cell_tensor = torch.zeros((n_graphs, 3, 3), dtype=torch.float64)
    for g in range(n_graphs):
        if g < len(cells) and cells[g] is not None:
            cell_tensor[g] = torch.tensor(cells[g], dtype=torch.float64)

    # Compute shifts = unit_shifts @ cell (per-edge, using the cell of its graph)
    shifts_np = np.zeros((n_edges, 3), dtype=np.float64)
    if n_edges > 0:
        src_nodes = edge_index_np[0]
        for e in range(n_edges):
            g = int(batch_np[src_nodes[e]])
            shifts_np[e] = unit_shifts_np[e] @ cells[g]

    data = {
        'positions': pos_t,
        'node_attrs': na_t,
        'edge_index': ei_t,
        'batch': batch_t,
        'ptr': ptr_t,
        'cell': cell_tensor,
        'shifts': torch.tensor(shifts_np, dtype=torch.float64),
        'unit_shifts': unit_shifts_t,
    }

    output = model(data, compute_force=True, compute_stress=True)

    result = {
        'positions': pos_np,
        'edge_index': edge_index_np,
        'node_attrs': na_np,
        'batch': batch_np,
        'unit_shifts': unit_shifts_np,
        'energy': output['energy'].detach().numpy(),
        'forces': output['forces'].detach().numpy(),
        'node_energy': output['node_energy'].detach().numpy(),
    }

    # Store per-graph cells
    stacked_cells = np.stack([cells[g] for g in range(n_graphs)])
    result['cell'] = stacked_cells
    result['shifts'] = unit_shifts_np
    if 'stress' in output:
        result['stress'] = output['stress'].detach().numpy()
    if 'virials' in output:
        result['virials'] = output['virials'].detach().numpy()

    return result


def main():
    print("=" * 70)
    print(" Generate Real Dataset + PT Reference (Milestone 10)")
    print("=" * 70)

    # Create model with same seed
    model = create_model()
    model.eval()
    print(f"\nModel created: {type(model).__name__}")
    print(f"  r_max={R_MAX}, num_interactions={NUM_INTERACTIONS}")
    print(f"  hidden_irreps={HIDDEN_IRREPS_STR}, correlation={CORRELATION}")

    # Create all structures
    molecules = create_molecules()
    crystals = create_crystals()
    batch_structures = create_batch_structures(molecules, crystals)

    # Add node_attrs to all structures
    for s in molecules + crystals:
        s['node_attrs'] = make_node_attrs(s['symbols'])

    all_single = molecules + crystals
    all_structures = all_single + batch_structures

    print(f"\nStructures: {len(molecules)} molecules + {len(crystals)} crystals + {len(batch_structures)} batches = {len(all_structures)} total")

    # Run inference and save results
    summary_rows = []

    for struct in all_structures:
        name = struct['name']
        n_atoms = len(struct['positions'])
        pbc = struct.get('pbc', False)
        is_batch = 'batch' in struct and struct['batch'].max() > 0
        is_batch_crystals = 'cells' in struct

        print(f"\n  {name} ({n_atoms} atoms, PBC={pbc}, batch={is_batch})")

        # Run inference
        if is_batch_crystals:
            result = run_batch_inference(model, struct)
        else:
            result = run_inference(model, struct)

        n_edges = result['edge_index'].shape[1]

        # Save extxyz for single structures (not batches)
        if not is_batch:
            extxyz_path = os.path.join(OUTPUT_DIR, f'{name}.extxyz')
            write_extxyz(
                extxyz_path, struct,
                energy=float(result['energy'].sum() if result['energy'].ndim > 0 else result['energy']),
                forces=result['forces'],
            )
            print(f"    extxyz: {extxyz_path}")

        # Save PT reference result
        pt_path = os.path.join(OUTPUT_DIR, f'pt_result_{name}.npz')
        np.savez(pt_path, **result)
        print(f"    Energy: {result['energy']}")
        print(f"    Forces max: {np.max(np.abs(result['forces'])):.6f}")
        if pbc and 'stress' in result:
            print(f"    Stress max: {np.max(np.abs(result['stress'])):.6e}")
        print(f"    PT result: {pt_path}")

        summary_rows.append({
            'name': name,
            'n_atoms': n_atoms,
            'n_edges': n_edges,
            'pbc': pbc,
            'batch': is_batch,
            'energy': float(result['energy'].sum() if result['energy'].ndim > 0 else result['energy']),
        })

    # Print summary table
    print(f"\n{'='*70}")
    print(" SUMMARY")
    print(f"{'='*70}")
    print(f"{'Name':<20} {'Atoms':>5} {'Edges':>6} {'PBC':>4} {'Batch':>5} {'Energy':>14}")
    print("-" * 70)
    for row in summary_rows:
        print(f"{row['name']:<20} {row['n_atoms']:>5} {row['n_edges']:>6} "
              f"{'T' if row['pbc'] else 'F':>4} {'T' if row['batch'] else 'F':>5} "
              f"{row['energy']:>14.6f}")
    print(f"{'='*70}")
    print(f" Total structures: {len(summary_rows)}")
    print(f" Output directory: {OUTPUT_DIR}")
    print(f"{'='*70}")


if __name__ == '__main__':
    main()
