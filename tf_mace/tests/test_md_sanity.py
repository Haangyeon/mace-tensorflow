"""
Milestone 8: MD Sanity Check
=============================

Velocity Verlet integration for 100 steps using TF MACE forces.
Verifies:
  - No NaN in positions, velocities, or energies
  - No energy explosion (|E| < 1e6 at each step)
  - Energy conservation (|E_final - E_initial| / |E_initial| < 0.1)

Usage:
    python tf_mace/test_md_sanity.py
"""

import os
import sys
import numpy as np
import tensorflow as tf

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

from tf_mace.model import MACEEnergyModel

REF_DIR = os.path.join(os.path.dirname(__file__), '..', 'ref_data')

# MD parameters
N_STEPS = 100
DT = 0.001  # femtosecond-scale timestep (arbitrary units)
TEMPERATURE = 0.01  # initial kinetic temperature (arbitrary units)


def decode_str(arr):
    if isinstance(arr, np.ndarray):
        return str(arr)
    return str(arr)


def build_model(data):
    num_interactions = int(data['num_interactions'])
    correlation = data['correlation'].tolist()
    hidden_irreps_str = decode_str(data['hidden_irreps_str'])
    num_elements = int(data['num_elements'])
    r_max = float(data['r_max'])
    num_bessel = int(data['num_bessel'])
    num_polynomial_cutoff = int(data['num_polynomial_cutoff'])
    max_ell = int(data['max_ell'])
    avg_num_neighbors = float(data['avg_num_neighbors'])
    if 'model_atomic_energies' in data:
        atomic_energies = data['model_atomic_energies']
    else:
        atomic_energies = data['atomic_energies']

    model = MACEEnergyModel(
        r_max=r_max,
        num_bessel=num_bessel,
        num_polynomial_cutoff=num_polynomial_cutoff,
        max_ell=max_ell,
        num_interactions=num_interactions,
        num_elements=num_elements,
        hidden_irreps=hidden_irreps_str,
        correlation=correlation,
        atomic_energies=atomic_energies,
        avg_num_neighbors=avg_num_neighbors,
        radial_MLP=[64, 64, 64],
        apply_cutoff=True,
        use_last_readout_only=False,
        dtype=tf.float64,
    )
    return model


def load_weights_into_model(model, data, case_name=None):
    """Load weights from energy reference data."""
    if case_name is not None:
        energy_file = os.path.join(REF_DIR, f'energy_{case_name}.npz')
        if os.path.exists(energy_file):
            edata = np.load(energy_file, allow_pickle=True)
        else:
            edata = data
    elif 'case_name' in data:
        cn = data['case_name']
        if isinstance(cn, np.ndarray):
            cn = str(cn)
        energy_file = os.path.join(REF_DIR, f'energy_{cn}.npz')
        if os.path.exists(energy_file):
            edata = np.load(energy_file, allow_pickle=True)
        else:
            edata = data
    else:
        edata = data

    if 'node_embedding_weight_flat' in edata:
        model.node_embedding.linear.weight.assign(
            edata['node_embedding_weight_flat'].astype(np.float64)
        )

    for i, interaction in enumerate(model.interactions):
        prefix = f'interaction{i}'
        if f'{prefix}_skip_tp_weight_flat' in edata:
            interaction.skip_tp.set_weights_from_flat(
                edata[f'{prefix}_skip_tp_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_weight_flat' in edata:
            interaction.linear_up.weight.assign(
                edata[f'{prefix}_linear_up_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_up_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_up_bias_flat']
            if bias.size > 0 and interaction.linear_up.use_bias:
                interaction.linear_up.bias.assign(bias.astype(np.float64))
        if f'{prefix}_conv_tp_weights_hs' in edata:
            hs = edata[f'{prefix}_conv_tp_weights_hs'].tolist()
            for j in range(len(hs) - 1):
                w = edata[f'{prefix}_conv_tp_weights_layer{j}_weight']
                interaction.conv_tp_weights.layer_weights[j].assign(w.astype(np.float64))
                for key, attr in [
                    (f'{prefix}_conv_tp_weights_layer{j}_h_in', 'layer_h_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_in', 'layer_var_in'),
                    (f'{prefix}_conv_tp_weights_layer{j}_var_out', 'layer_var_out'),
                    (f'{prefix}_conv_tp_weights_layer{j}_has_act', 'layer_has_act'),
                ]:
                    if key in edata:
                        val = edata[key]
                        getattr(interaction.conv_tp_weights, attr)[j] = int(val) if 'h_in' in key or 'has_act' in key else float(val)
        if f'{prefix}_linear_weight_flat' in edata:
            interaction.linear.weight.assign(
                edata[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and interaction.linear.use_bias:
                interaction.linear.bias.assign(bias.astype(np.float64))

    for i, product in enumerate(model.products):
        prefix = f'product{i}'
        sc_prefix = f'{prefix}_sc'
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            for nu in range(1, contraction.correlation + 1):
                key = f'{sc_prefix}_contraction{j}_U_{nu}'
                if key in edata:
                    contraction.set_U_matrix(nu, edata[key])
            key_max = f'{sc_prefix}_contraction{j}_weights_max'
            if key_max in edata:
                weights_max = edata[key_max]
                weights_list = []
                k = 0
                while f'{sc_prefix}_contraction{j}_weights_{k}' in edata:
                    weights_list.append(edata[f'{sc_prefix}_contraction{j}_weights_{k}'])
                    k += 1
                contraction.set_weights_from_numpy(weights_max, weights_list)
        if f'{prefix}_linear_weight_flat' in edata:
            product.linear.weight.assign(
                edata[f'{prefix}_linear_weight_flat'].astype(np.float64)
            )
        if f'{prefix}_linear_bias_flat' in edata:
            bias = edata[f'{prefix}_linear_bias_flat']
            if bias.size > 0 and product.linear.use_bias:
                product.linear.bias.assign(bias.astype(np.float64))

    for i, readout in enumerate(model.readouts):
        prefix = f'readout{i}'
        is_nonlinear = bool(edata.get(f'{prefix}_is_nonlinear', False))
        if is_nonlinear:
            for ln in ['linear_1', 'linear_2']:
                if f'{prefix}_{ln}_weight_flat' in edata:
                    getattr(readout, ln).weight.assign(
                        edata[f'{prefix}_{ln}_weight_flat'].astype(np.float64)
                    )
                if f'{prefix}_{ln}_bias_flat' in edata:
                    bias = edata[f'{prefix}_{ln}_bias_flat']
                    if bias.size > 0 and getattr(readout, ln).use_bias:
                        getattr(readout, ln).bias.assign(bias.astype(np.float64))
        else:
            if f'{prefix}_weight_flat' in edata:
                readout.linear.weight.assign(
                    edata[f'{prefix}_weight_flat'].astype(np.float64)
                )
            if f'{prefix}_bias_flat' in edata:
                bias = edata[f'{prefix}_bias_flat']
                if bias.size > 0 and readout.linear.use_bias:
                    readout.linear.bias.assign(bias.astype(np.float64))


def build_neighbor_list(positions_np, r_max, batch_np=None):
    """Build edge_index from positions using a simple distance-based neighbor list.

    Args:
        positions_np: (n_atoms, 3) numpy array
        r_max: cutoff radius
        batch_np: (n_atoms,) batch assignment (optional)

    Returns:
        edge_index: (2, n_edges) numpy array
    """
    n_atoms = len(positions_np)
    edges = []
    for i in range(n_atoms):
        for j in range(n_atoms):
            if i == j:
                continue
            # Skip cross-graph edges
            if batch_np is not None and batch_np[i] != batch_np[j]:
                continue
            dist = np.linalg.norm(positions_np[j] - positions_np[i])
            if dist < r_max:
                edges.append([i, j])

    if len(edges) == 0:
        return np.zeros((2, 0), dtype=np.int32)
    return np.array(edges, dtype=np.int32).T


def compute_energy_and_forces(model, positions_np, edge_index_np, node_attrs_np,
                               batch_np):
    """Compute energy and forces using the TF model."""
    inputs = {
        'positions': tf.constant(positions_np, dtype=tf.float64),
        'edge_index': tf.constant(edge_index_np, dtype=tf.int32),
        'node_attrs': tf.constant(node_attrs_np, dtype=tf.float64),
        'batch': tf.constant(batch_np, dtype=tf.int32),
    }
    result = model(inputs, compute_force=True)
    energy = result['energy'].numpy()
    forces = result['forces'].numpy()
    return energy, forces


def velocity_verlet_step(model, positions, velocities, forces, masses,
                         edge_index_np, node_attrs_np, batch_np, dt, r_max):
    """Single Velocity Verlet integration step.

    Args:
        model: MACEEnergyModel
        positions: (n_atoms, 3) current positions
        velocities: (n_atoms, 3) current velocities
        forces: (n_atoms, 3) current forces
        masses: (n_atoms,) atomic masses
        edge_index_np: (2, n_edges) edge index
        node_attrs_np: (n_atoms, num_elements) one-hot attributes
        batch_np: (n_atoms,) batch assignment
        dt: timestep
        r_max: cutoff for neighbor list

    Returns:
        new_positions, new_velocities, new_forces, new_energy
    """
    n_atoms = len(positions)
    acc = forces / masses[:, np.newaxis]

    # Half-step velocity
    velocities_half = velocities + 0.5 * dt * acc

    # Full-step position
    new_positions = positions + dt * velocities_half

    # Rebuild neighbor list
    new_edge_index = build_neighbor_list(new_positions, r_max, batch_np)

    # Compute new forces
    new_energy, new_forces = compute_energy_and_forces(
        model, new_positions, new_edge_index, node_attrs_np, batch_np
    )

    # Complete velocity step
    new_acc = new_forces / masses[:, np.newaxis]
    new_velocities = velocities_half + 0.5 * dt * new_acc

    return new_positions, new_velocities, new_forces, new_energy


def test_md_sanity(case_name):
    """Run Velocity Verlet MD for N_STEPS and check stability."""
    filepath = os.path.join(REF_DIR, f'energy_{case_name}.npz')
    if not os.path.exists(filepath):
        return None

    data = np.load(filepath, allow_pickle=True)
    model = build_model(data)
    load_weights_into_model(model, data, case_name=case_name)

    # Extract initial data
    positions = data['positions'].copy().astype(np.float64)
    node_attrs = data['node_attrs'].copy().astype(np.float64)
    batch = data['batch'].copy().astype(np.int32)
    r_max = float(data['r_max'])

    n_atoms = len(positions)

    # Use unit masses (simplified)
    masses = np.ones(n_atoms, dtype=np.float64)

    # Build initial neighbor list
    edge_index = build_neighbor_list(positions, r_max, batch)

    # Compute initial energy and forces
    energy, forces = compute_energy_and_forces(
        model, positions, edge_index, node_attrs, batch
    )

    # Initialize velocities from Maxwell-Boltzmann-like distribution
    rng = np.random.RandomState(42)
    velocities = rng.randn(n_atoms, 3).astype(np.float64) * np.sqrt(TEMPERATURE)

    # Remove center-of-mass velocity
    total_mass = masses.sum()
    com_velocity = np.sum(masses[:, np.newaxis] * velocities, axis=0) / total_mass
    velocities -= com_velocity

    # Compute initial kinetic energy
    ke_initial = 0.5 * np.sum(masses[:, np.newaxis] * velocities**2)
    total_e_initial = float(energy[0]) + ke_initial

    # Run MD
    energies = [float(energy[0])]
    total_energies = [total_e_initial]
    no_nan = True
    no_explosion = True

    for step in range(1, N_STEPS + 1):
        positions, velocities, forces, energy = velocity_verlet_step(
            model, positions, velocities, forces, masses,
            edge_index, node_attrs, batch, DT, r_max
        )

        e = float(energy[0])
        ke = 0.5 * np.sum(masses[:, np.newaxis] * velocities**2)
        total_e = e + ke

        energies.append(e)
        total_energies.append(total_e)

        # Check for NaN
        if (np.isnan(positions).any() or np.isnan(velocities).any()
                or np.isnan(e)):
            no_nan = False
            break

        # Check for explosion
        if abs(e) > 1e6:
            no_explosion = False
            break

    # Energy conservation check
    if no_nan and no_explosion:
        e_drift = abs(total_energies[-1] - total_energies[0])
        e_rel = e_drift / max(abs(total_energies[0]), 1e-10)
        energy_conserved = e_rel < 0.1  # 10% tolerance for short MD
    else:
        e_drift = float('inf')
        e_rel = float('inf')
        energy_conserved = False

    data.close()
    return {
        'no_nan': no_nan,
        'no_explosion': no_explosion,
        'energy_conserved': energy_conserved,
        'e_initial': total_energies[0],
        'e_final': total_energies[-1] if no_nan else float('nan'),
        'e_drift': e_drift,
        'e_rel': e_rel,
        'n_steps_completed': len(energies) - 1,
        'pass': no_nan and no_explosion and energy_conserved,
    }


def main():
    print("=" * 60)
    print(" Milestone 8: MD Sanity Check (Velocity Verlet)")
    print("=" * 60)
    print(f" N_steps={N_STEPS}, dt={DT}, T_init={TEMPERATURE}")
    print(f" TensorFlow: {tf.__version__}")

    cases = ['case1_H2O', 'case2_CH4']

    results = {}
    for case in cases:
        print(f"\n{'='*60}")
        print(f"Test Case: {case}")
        print(f"{'='*60}")

        r = test_md_sanity(case)
        if r is None:
            print(f"  SKIP (no data)")
            continue

        status = "PASS" if r['pass'] else "FAIL"
        print(f"  NaN check: {'OK' if r['no_nan'] else 'FAILED'}")
        print(f"  Explosion check: {'OK' if r['no_explosion'] else 'FAILED'}")
        print(f"  Steps completed: {r['n_steps_completed']}")
        print(f"  E_initial={r['e_initial']:.6f}, E_final={r['e_final']:.6f}")
        print(f"  E_drift={r['e_drift']:.2e}, E_rel={r['e_rel']:.2e}")
        print(f"  Energy conserved: {'YES' if r['energy_conserved'] else 'NO'}")
        print(f"  Status: {status}")

        results[case] = r

    # Summary
    print(f"\n{'='*60}")
    print(" Milestone 8 Summary: MD Sanity")
    print(f"{'='*60}")
    print(f"| System | NaN | Explosion | E_conserved | Steps | Status |")
    print(f"|---|---|---|---|---|---|")
    for case, r in results.items():
        status = "PASS" if r['pass'] else "FAIL"
        print(f"| {case} | {'OK' if r['no_nan'] else 'FAIL'} | "
              f"{'OK' if r['no_explosion'] else 'FAIL'} | "
              f"{'YES' if r['energy_conserved'] else 'NO'} | "
              f"{r['n_steps_completed']} | {status} |")

    total = len(results)
    passed = sum(1 for r in results.values() if r['pass'])
    print(f"\n  {passed}/{total} passed")


if __name__ == '__main__':
    main()
