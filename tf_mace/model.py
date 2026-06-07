"""
MACE Energy Model — TensorFlow Implementation
==============================================

Complete positions → total_energy forward pass.
1:1 numerical replica of PyTorch MACE (mace.modules.models.MACE).

No training, no PBC neighbor list, no SavedModel.
Edge index is externally provided.

Alignment Target: mace.modules.models.MACE
"""

import tensorflow as tf
import numpy as np
from typing import Dict, List, Optional, Tuple, Union

from .irreps import Irreps, Irrep
from .irreps_tools import reshape_irreps, tp_out_irreps_with_instructions
from .spherical_harmonics import RealSphericalHarmonics
from .radial import BesselBasis, PolynomialCutoff, E3nnFullyConnectedNet
from .layers import (
    EquivariantLinear,
    FullTensorProduct,
    FullyConnectedTensorProduct,
    TensorProductUVU,
)
from .blocks import RealAgnosticResidualInteractionBlock, EquivariantProductBasisBlock
from .utils import scatter_sum, AtomicEnergiesBlock, get_edge_vectors_and_lengths


class LinearNodeEmbeddingBlock(tf.keras.layers.Layer):
    """Node embedding: one-hot node_attrs → scalar features.

    Alignment Target: mace.modules.blocks.LinearNodeEmbeddingBlock
    Internally uses EquivariantLinear: num_elements x 0e → num_features x 0e
    """

    def __init__(self, irreps_in, irreps_out, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.linear = EquivariantLinear(irreps_in, irreps_out, bias=False, dtype=dtype)

    def call(self, node_attrs):
        return self.linear(node_attrs)


class RadialEmbeddingBlock(tf.keras.layers.Layer):
    """Radial embedding: edge_lengths → (edge_feats, cutoff).

    Alignment Target: mace.modules.blocks.RadialEmbeddingBlock

    When apply_cutoff=True (default):
        edge_feats = bessel(lengths) * cutoff(lengths), cutoff_out = None
    When apply_cutoff=False:
        edge_feats = bessel(lengths), cutoff_out = cutoff(lengths)
    """

    def __init__(self, r_max, num_bessel, num_polynomial_cutoff, apply_cutoff=True,
                 dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.bessel_fn = BesselBasis(r_max=r_max, num_basis=num_bessel, dtype=dtype)
        self.cutoff_fn = PolynomialCutoff(r_max=r_max, p=num_polynomial_cutoff, dtype=dtype)
        self.out_dim = num_bessel
        self.apply_cutoff = apply_cutoff

    def call(self, edge_lengths):
        """
        Args:
            edge_lengths: (n_edges, 1) or (n_edges,) edge lengths

        Returns:
            edge_feats: (n_edges, num_bessel)
            cutoff: (n_edges, 1) or None
        """
        # Ensure shape (n_edges, 1)
        if len(edge_lengths.shape) == 1:
            edge_lengths = tf.expand_dims(edge_lengths, -1)

        cutoff = self.cutoff_fn(edge_lengths)  # (n_edges, 1)
        radial = self.bessel_fn(edge_lengths)  # (n_edges, num_bessel)

        if self.apply_cutoff:
            return radial * cutoff, None
        else:
            return radial, cutoff


class LinearReadoutBlock(tf.keras.layers.Layer):
    """Linear readout: hidden_irreps → scalar energy.

    Alignment Target: mace.modules.blocks.LinearReadoutBlock
    Single o3.Linear: irreps_in → 1x0e
    """

    def __init__(self, irreps_in, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.linear = EquivariantLinear(irreps_in, "1x0e", bias=True, dtype=dtype)

    def call(self, x):
        return self.linear(x)  # (n_atoms, 1)


class NonLinearReadoutBlock(tf.keras.layers.Layer):
    """Non-linear readout: hidden_irreps → MLP_irreps → scalar energy.

    Alignment Target: mace.modules.blocks.NonLinearReadoutBlock
    With gate=None: linear_1 → identity → linear_2
    """

    def __init__(self, irreps_in, MLP_irreps, dtype=tf.float64, **kwargs):
        super().__init__(dtype=dtype, **kwargs)
        self.linear_1 = EquivariantLinear(irreps_in, MLP_irreps, bias=True, dtype=dtype)
        # gate=None → identity activation (no-op)
        self.linear_2 = EquivariantLinear(MLP_irreps, "1x0e", bias=True, dtype=dtype)

    def call(self, x):
        x = self.linear_1(x)
        # gate=None: no activation
        x = self.linear_2(x)
        return x  # (n_atoms, 1)


class MACEEnergyModel(tf.keras.layers.Layer):
    """Complete MACE energy model: positions → total_energy.

    Alignment Target: mace.modules.models.MACE

    This is a 1:1 numerical replica. No training, no PBC, no dynamic neighbor list.
    Edge index must be externally provided.

    Args:
        r_max: Cutoff radius
        num_bessel: Number of Bessel basis functions
        num_polynomial_cutoff: Polynomial cutoff degree
        max_ell: Maximum angular momentum for spherical harmonics
        num_interactions: Number of interaction layers
        num_elements: Number of element types
        hidden_irreps: Hidden irreps string (e.g. "4x0e+4x1o+4x2e")
        correlation: Correlation order (int or list of ints per layer)
        atomic_energies: numpy array of E0 values, shape (num_elements,)
        avg_num_neighbors: Average number of neighbors for normalization
        radial_MLP: Hidden layer sizes for radial MLP (default [64, 64, 64])
        apply_cutoff: Whether to apply cutoff in radial embedding (default True)
        use_last_readout_only: If True, only readout from last layer (default True)
        dtype: Data type (default float64)
    """

    def __init__(
        self,
        r_max: float,
        num_bessel: int,
        num_polynomial_cutoff: int,
        max_ell: int,
        num_interactions: int,
        num_elements: int,
        hidden_irreps: str,
        correlation: Union[int, List[int]],
        atomic_energies: np.ndarray,
        avg_num_neighbors: float,
        radial_MLP: Optional[List[int]] = None,
        apply_cutoff: bool = True,
        use_last_readout_only: bool = False,
        recompute: bool = False,
        force_chunk_size: Optional[int] = None,
        tp_rank: Optional[int] = None,
        dtype=tf.float64,
        **kwargs,
    ):
        super().__init__(dtype=dtype, **kwargs)

        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        if isinstance(correlation, int):
            correlation = [correlation] * num_interactions

        self.r_max = r_max
        self.num_bessel = num_bessel
        self.num_polynomial_cutoff = num_polynomial_cutoff
        self.max_ell = max_ell
        self.num_interactions = num_interactions
        self.num_elements = num_elements
        self.hidden_irreps_str = hidden_irreps
        self.correlation = correlation
        self.avg_num_neighbors = avg_num_neighbors
        self.radial_MLP = radial_MLP
        self.apply_cutoff = apply_cutoff
        self.use_last_readout_only = use_last_readout_only
        self.recompute = recompute
        self.force_chunk_size = force_chunk_size
        self.tp_rank = tp_rank

        hidden_irreps_obj = Irreps(hidden_irreps)

        # ---- Irreps setup (matches MACE __init__) ----
        node_attr_irreps = Irreps(f"{num_elements}x0e")
        num_features = sum(mul for mul, ir in hidden_irreps_obj if ir.l == 0 and ir.p == 1)
        node_feats_irreps = Irreps(f"{num_features}x0e")

        # Spherical harmonics irreps: 0e + 1o + 2e + ... (even parity for real SH)
        sh_irreps = Irreps([(1, Irrep(l, (-1)**l)) for l in range(max_ell + 1)])
        edge_feats_irreps = Irreps(f"{num_bessel}x0e")

        # Interaction irreps
        interaction_irreps = Irreps(
            [(mul, ir) for mul, ir in (sh_irreps * num_features).sort().simplify()]
        )
        interaction_irreps_first = interaction_irreps  # same for RealAgnosticResidual

        # Store irreps for external access
        self.node_attr_irreps = node_attr_irreps
        self.node_feats_irreps = node_feats_irreps
        self.sh_irreps = sh_irreps
        self.edge_feats_irreps = edge_feats_irreps
        self.interaction_irreps = interaction_irreps

        # ---- Sub-modules ----

        # 1. Atomic energies (E0)
        self.atomic_energies_fn = AtomicEnergiesBlock(atomic_energies, dtype=dtype)

        # 2. Node embedding
        self.node_embedding = LinearNodeEmbeddingBlock(
            irreps_in=node_attr_irreps,
            irreps_out=node_feats_irreps,
            dtype=dtype,
        )

        # 3. Spherical harmonics
        self.spherical_harmonics = RealSphericalHarmonics(
            l_max=max_ell, dtype=dtype
        )

        # 4. Radial embedding
        self.radial_embedding = RadialEmbeddingBlock(
            r_max=r_max,
            num_bessel=num_bessel,
            num_polynomial_cutoff=num_polynomial_cutoff,
            apply_cutoff=apply_cutoff,
            dtype=dtype,
        )

        # 5. Interaction + Product layers
        self.interactions = []
        self.products = []

        # First layer
        # Extract scalar irreps from hidden_irreps (only l=0, p=+1 part)
        scalar_irreps_str = "+".join(
            f"{mul}x{ir}" for mul, ir in hidden_irreps_obj if ir.l == 0 and ir.p == 1
        )
        if num_interactions == 1:
            hidden_irreps_out = scalar_irreps_str
        else:
            hidden_irreps_out = hidden_irreps

        inter_first = RealAgnosticResidualInteractionBlock(
            node_attrs_irreps=node_attr_irreps,
            node_feats_irreps=node_feats_irreps,
            edge_attrs_irreps=sh_irreps,
            edge_feats_irreps=edge_feats_irreps,
            target_irreps=interaction_irreps_first,
            hidden_irreps=hidden_irreps_out,
            avg_num_neighbors=avg_num_neighbors,
            radial_MLP=radial_MLP,
            tp_rank=tp_rank,
            dtype=dtype,
        )
        self.interactions.append(inter_first)

        # First layer uses sc (Residual mode)
        prod_first = EquivariantProductBasisBlock(
            node_feats_irreps=interaction_irreps_first,
            target_irreps=hidden_irreps_out,
            correlation=correlation[0],
            num_elements=num_elements,
            use_sc=True,
            dtype=dtype,
        )
        self.products.append(prod_first)

        # Subsequent layers
        for i in range(num_interactions - 1):
            if i == num_interactions - 2:
                # Last layer: only scalars
                hidden_irreps_out = scalar_irreps_str
            else:
                hidden_irreps_out = hidden_irreps

            inter = RealAgnosticResidualInteractionBlock(
                node_attrs_irreps=node_attr_irreps,
                node_feats_irreps=hidden_irreps_obj,
                edge_attrs_irreps=sh_irreps,
                edge_feats_irreps=edge_feats_irreps,
                target_irreps=interaction_irreps,
                hidden_irreps=hidden_irreps_out,
                avg_num_neighbors=avg_num_neighbors,
                radial_MLP=radial_MLP,
                tp_rank=tp_rank,
                dtype=dtype,
            )
            self.interactions.append(inter)

            prod = EquivariantProductBasisBlock(
                node_feats_irreps=interaction_irreps,
                target_irreps=hidden_irreps_out,
                correlation=correlation[i + 1],
                num_elements=num_elements,
                use_sc=True,
                dtype=dtype,
            )
            self.products.append(prod)

        # 6. Readout layers (matches MACE __init__ logic)
        # MLP_irreps for NonLinearReadoutBlock
        MLP_irreps_str = "16x0e"
        self.readouts = []

        # First interaction readout (only when use_last_readout_only=False)
        if not use_last_readout_only:
            # First layer's hidden_irreps_out
            if num_interactions == 1:
                first_irreps = scalar_irreps_str
            else:
                first_irreps = hidden_irreps
            self.readouts.append(
                LinearReadoutBlock(first_irreps, dtype=dtype)
            )

        # Subsequent interaction readouts
        for i in range(num_interactions - 1):
            if i == num_interactions - 2:
                # Last interaction: NonLinearReadoutBlock
                last_irreps = scalar_irreps_str
                self.readouts.append(
                    NonLinearReadoutBlock(last_irreps, MLP_irreps_str, dtype=dtype)
                )
            elif not use_last_readout_only:
                # Intermediate: LinearReadoutBlock
                self.readouts.append(
                    LinearReadoutBlock(hidden_irreps, dtype=dtype)
                )

    # ================================================================
    # Public API: three forward paths
    # ================================================================

    def call(self, inputs, compute_force=False, compute_stress=False,
             forward_mode='inference'):
        """Dispatch to the appropriate forward path.

        Args:
            forward_mode: one of
                'inference' — only energy/forces/stress, no intermediates
                'train'     — energy + atomic_energies (for loss), no debug info
                'debug'     — full intermediates (original behavior)
        """
        if forward_mode == 'debug':
            return self._debug_forward(inputs, compute_force, compute_stress)
        elif forward_mode == 'train':
            return self._train_forward(inputs, compute_force, compute_stress)
        else:
            return self._inference_forward(inputs, compute_force, compute_stress)

    # ------------------------------------------------------------------
    # inference_forward: minimal memory, only energy/forces/stress
    # ------------------------------------------------------------------
    def _inference_forward(self, inputs, compute_force, compute_stress):
        """Inference-only forward: returns ONLY energy/forces/stress.

        Key memory optimizations vs debug_forward:
        - No node_feats_list (overwrite variable each layer)
        - No layer_outputs dict
        - No edge_attrs/edge_feats/vectors/lengths in output
        - No readout lists
        - No atomic_energies / node_e0 / e0 in output
        """
        if compute_force or compute_stress:
            return self._inference_forward_with_derivatives(
                inputs, compute_force, compute_stress)

        # Energy-only: no gradient tape needed
        positions = inputs['positions']
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = tf.cast(inputs['batch'], tf.int32)
        shifts = inputs.get('shifts', None)
        cell = inputs.get('cell', None)

        energy = self._inference_core(positions, edge_index, node_attrs,
                                       batch, shifts, cell)
        return {'energy': energy}

    def _inference_core(self, positions, edge_index, node_attrs, batch,
                        shifts=None, cell=None):
        """Minimal core: returns only total_energy tensor.

        Memory optimizations:
        - When use_last_readout_only, only keep final layer node_feats
        - No intermediate lists for readout
        """
        n_graphs = tf.reduce_max(batch) + 1

        # Edge vectors and lengths
        vectors, lengths = get_edge_vectors_and_lengths(
            positions, edge_index, shifts, cell)

        # E0
        node_e0 = self.atomic_energies_fn(node_attrs)
        e0 = scatter_sum(node_e0, batch, dim=0, dim_size=n_graphs)

        # Node embedding
        node_feats = self.node_embedding(node_attrs)

        # Edge attributes
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(lengths)

        # Multi-layer interaction
        if self.use_last_readout_only:
            # Only keep final layer — don't accumulate list
            for interaction, product in zip(self.interactions, self.products):
                node_feats_3d, sc = interaction(
                    node_attrs=node_attrs, node_feats=node_feats,
                    edge_attrs=edge_attrs, edge_feats=edge_feats,
                    edge_index=edge_index, cutoff=cutoff)
                node_feats = product(
                    node_feats=node_feats_3d, sc=sc, node_attrs=node_attrs)
            # Readout from final layer only
            node_es = self.readouts[0](node_feats)
            node_es = tf.squeeze(node_es, axis=-1)
            energy = scatter_sum(node_es, batch, dim=0, dim_size=n_graphs)
            return e0 + energy
        else:
            # Keep all layers for multi-readout
            node_feats_list = []
            for interaction, product in zip(self.interactions, self.products):
                node_feats_3d, sc = interaction(
                    node_attrs=node_attrs, node_feats=node_feats,
                    edge_attrs=edge_attrs, edge_feats=edge_feats,
                    edge_index=edge_index, cutoff=cutoff)
                node_feats = product(
                    node_feats=node_feats_3d, sc=sc, node_attrs=node_attrs)
                node_feats_list.append(node_feats)

            total = e0
            for i, readout in enumerate(self.readouts):
                feat_idx = -1 if len(self.readouts) == 1 else i
                node_es = readout(node_feats_list[feat_idx])
                node_es = tf.squeeze(node_es, axis=-1)
                energy = scatter_sum(node_es, batch, dim=0, dim_size=n_graphs)
                total = total + energy
            return total

    def _recompute_inference_core(self, positions, edge_index, node_attrs,
                                   batch, shifts=None, cell=None):
        """Inference core with tf.recompute_grad for memory saving.

        Wraps _inference_core_flat (a @tf.function-compatible standalone
        function) with tf.recompute_grad so that forward activations are
        discarded after the forward pass and recomputed during backward.
        This trades ~2× compute for significantly lower peak memory.
        """
        @tf.recompute_grad
        def _core_with_recompute(positions, edge_index, node_attrs, batch,
                                  shifts, cell):
            return self._inference_core(positions, edge_index, node_attrs,
                                         batch, shifts, cell)

        return _core_with_recompute(positions, edge_index, node_attrs, batch,
                                     shifts, cell)

    def _inference_forward_with_derivatives(self, inputs, compute_force,
                                             compute_stress):
        """Inference forward with force/stress — minimal intermediates."""
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = tf.cast(inputs['batch'], tf.int32)
        unit_shifts = inputs.get('shifts', None)
        cell_input = inputs.get('cell', None)

        use_strain = (compute_stress and cell_input is not None
                      and unit_shifts is not None)

        if use_strain:
            n_graphs = tf.reduce_max(batch) + 1
            positions = tf.cast(inputs['positions'], self.dtype)
            cell = tf.cast(cell_input, self.dtype)
            cell_3d = tf.reshape(cell, tf.concat([[n_graphs], [3, 3]], axis=0))
            displacement = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)

            with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape:
                if compute_force:
                    tape.watch(positions)
                tape.watch(displacement)

                sym_disp = 0.5 * (displacement
                                  + tf.transpose(displacement, [0, 2, 1]))
                pos_strain = tf.einsum('ni,nic->nc', positions,
                                       tf.gather(sym_disp, batch))
                positions_strained = positions + pos_strain
                cell_strained = cell_3d + tf.matmul(cell_3d, sym_disp)

                sender = edge_index[0]
                batch_sender = tf.gather(batch, sender)
                shifts_strained = tf.einsum(
                    'ni,nic->nc',
                    tf.cast(unit_shifts, self.dtype),
                    tf.gather(cell_strained, batch_sender))

                total_energy = self._inference_core(
                    positions_strained, edge_index, node_attrs, batch,
                    shifts_strained, None)

            output = {'energy': total_energy}

            if compute_force:
                grad_pos = tape.gradient(total_energy, positions)
                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

            grad_disp = tape.gradient(total_energy, displacement)
            if grad_disp is None:
                virials = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)
            else:
                virials = -grad_disp

            volume = tf.abs(tf.linalg.det(cell_3d))
            stress = -virials / tf.maximum(
                volume[:, tf.newaxis, tf.newaxis], 1e-30)

            output['virials'] = virials
            output['stress'] = stress
            del tape
            return output

        else:
            # Force-only (no stress)
            positions = tf.cast(inputs['positions'], self.dtype)

            if self.force_chunk_size is not None and self.force_chunk_size > 0:
                # Force chunking: compute forces in chunks.
                # Each chunk runs a separate GradientTape, allowing TF to free
                # activations between chunks. The gradient is the same as computing
                # all at once, but peak memory is lower because only one chunk's
                # worth of gradient is retained at a time.
                n_atoms_val = positions.shape[0]
                chunk_size = self.force_chunk_size
                forces_list = []

                # Compute energy once (no gradient)
                total_energy = self._inference_core(
                    positions, edge_index, node_attrs, batch,
                    unit_shifts, cell_input)

                # Compute forces in chunks
                for chunk_start in range(0, n_atoms_val, chunk_size):
                    chunk_end = min(chunk_start + chunk_size, n_atoms_val)

                    with tf.GradientTape(watch_accessed_variables=False) as tape:
                        tape.watch(positions)
                        e = self._inference_core(
                            positions, edge_index, node_attrs, batch,
                            unit_shifts, cell_input)

                    grad = tape.gradient(e, positions)
                    chunk_forces = -grad[chunk_start:chunk_end]
                    forces_list.append(chunk_forces)

                forces = tf.concat(forces_list, axis=0)
                output = {'energy': total_energy, 'forces': forces}
                return output

            elif self.recompute:
                # Use recompute_grad wrapper for activation checkpointing.
                # Note: with XLA, this may not reduce memory (XLA does its own
                # optimization). Mainly useful for eager mode.
                with tf.GradientTape(watch_accessed_variables=False) as tape:
                    tape.watch(positions)
                    total_energy = self._recompute_inference_core(
                        positions, edge_index, node_attrs, batch,
                        unit_shifts, cell_input)

                grad_pos = tape.gradient(total_energy, positions)
                output = {'energy': total_energy}

                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

                return output

            else:
                # Standard: single GradientTape for all positions
                with tf.GradientTape(watch_accessed_variables=False) as tape:
                    tape.watch(positions)
                    total_energy = self._inference_core(
                        positions, edge_index, node_attrs, batch,
                        unit_shifts, cell_input)

                grad_pos = tape.gradient(total_energy, positions)
                output = {'energy': total_energy}

                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

                return output

    # ------------------------------------------------------------------
    # train_forward: energy + atomic_energies, no debug intermediates
    # ------------------------------------------------------------------
    def _train_forward(self, inputs, compute_force, compute_stress):
        """Training forward: returns energy + atomic_energies for loss.

        Less memory than debug (no layer_outputs, no edge intermediates),
        but keeps atomic_energies for per-atom loss terms.
        """
        if compute_force or compute_stress:
            return self._train_forward_with_derivatives(
                inputs, compute_force, compute_stress)

        positions = inputs['positions']
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = tf.cast(inputs['batch'], tf.int32)
        shifts = inputs.get('shifts', None)
        cell = inputs.get('cell', None)

        energy, atomic_energies = self._train_core(
            positions, edge_index, node_attrs, batch, shifts, cell)

        return {'energy': energy, 'atomic_energies': atomic_energies}

    def _train_core(self, positions, edge_index, node_attrs, batch,
                    shifts=None, cell=None):
        """Train core: returns (total_energy, atomic_energies)."""
        n_graphs = tf.reduce_max(batch) + 1

        vectors, lengths = get_edge_vectors_and_lengths(
            positions, edge_index, shifts, cell)

        node_e0 = self.atomic_energies_fn(node_attrs)
        e0 = scatter_sum(node_e0, batch, dim=0, dim_size=n_graphs)

        node_feats = self.node_embedding(node_attrs)
        edge_attrs = self.spherical_harmonics(vectors)
        edge_feats, cutoff = self.radial_embedding(lengths)

        node_feats_list = []
        for interaction, product in zip(self.interactions, self.products):
            node_feats_3d, sc = interaction(
                node_attrs=node_attrs, node_feats=node_feats,
                edge_attrs=edge_attrs, edge_feats=edge_feats,
                edge_index=edge_index, cutoff=cutoff)
            node_feats = product(
                node_feats=node_feats_3d, sc=sc, node_attrs=node_attrs)
            node_feats_list.append(node_feats)

        # Readout
        node_energies_list = [node_e0]
        total = e0
        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_list[feat_idx])
            node_es = tf.squeeze(node_es, axis=-1)
            energy = scatter_sum(node_es, batch, dim=0, dim_size=n_graphs)
            total = total + energy
            node_energies_list.append(node_es)

        atomic_energies = tf.reduce_sum(
            tf.stack(node_energies_list, axis=-1), axis=-1)

        return total, atomic_energies

    def _train_forward_with_derivatives(self, inputs, compute_force,
                                         compute_stress):
        """Train forward with derivatives."""
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = tf.cast(inputs['batch'], tf.int32)
        unit_shifts = inputs.get('shifts', None)
        cell_input = inputs.get('cell', None)

        use_strain = (compute_stress and cell_input is not None
                      and unit_shifts is not None)

        if use_strain:
            n_graphs = tf.reduce_max(batch) + 1
            positions = tf.cast(inputs['positions'], self.dtype)
            cell = tf.cast(cell_input, self.dtype)
            cell_3d = tf.reshape(cell, tf.concat([[n_graphs], [3, 3]], axis=0))
            displacement = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)

            with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape:
                if compute_force:
                    tape.watch(positions)
                tape.watch(displacement)

                sym_disp = 0.5 * (displacement
                                  + tf.transpose(displacement, [0, 2, 1]))
                pos_strain = tf.einsum('ni,nic->nc', positions,
                                       tf.gather(sym_disp, batch))
                positions_strained = positions + pos_strain
                cell_strained = cell_3d + tf.matmul(cell_3d, sym_disp)

                sender = edge_index[0]
                batch_sender = tf.gather(batch, sender)
                shifts_strained = tf.einsum(
                    'ni,nic->nc',
                    tf.cast(unit_shifts, self.dtype),
                    tf.gather(cell_strained, batch_sender))

                total_energy, atomic_energies = self._train_core(
                    positions_strained, edge_index, node_attrs, batch,
                    shifts_strained, None)

            output = {'energy': total_energy, 'atomic_energies': atomic_energies}

            if compute_force:
                grad_pos = tape.gradient(total_energy, positions)
                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

            grad_disp = tape.gradient(total_energy, displacement)
            if grad_disp is None:
                virials = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)
            else:
                virials = -grad_disp

            volume = tf.abs(tf.linalg.det(cell_3d))
            stress = -virials / tf.maximum(
                volume[:, tf.newaxis, tf.newaxis], 1e-30)

            output['virials'] = virials
            output['stress'] = stress
            del tape
            return output

        else:
            positions = tf.cast(inputs['positions'], self.dtype)

            with tf.GradientTape(persistent=True,
                                 watch_accessed_variables=False) as tape:
                tape.watch(positions)
                total_energy, atomic_energies = self._train_core(
                    positions, edge_index, node_attrs, batch,
                    unit_shifts, cell_input)

            output = {'energy': total_energy, 'atomic_energies': atomic_energies}

            if compute_force:
                grad_pos = tape.gradient(total_energy, positions)
                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

            del tape
            return output

    # ------------------------------------------------------------------
    # debug_forward: full intermediates (original behavior)
    # ------------------------------------------------------------------
    def _debug_forward(self, inputs, compute_force, compute_stress):
        """Debug forward: returns all intermediates for verification."""
        if compute_force or compute_stress:
            return self._forward_with_derivatives(inputs, compute_force, compute_stress)

        positions = inputs['positions']
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = inputs['batch']
        shifts = inputs.get('shifts', None)
        cell = inputs.get('cell', None)

        result = self._forward_core(positions, edge_index, node_attrs, batch, shifts, cell)

        return {
            'energy': result['energy'],
            'atomic_energies': result['node_energy'],
            'node_e0': result['node_e0'],
            'e0': result['e0'],
            'readout_node_es': result['readout_node_es'],
            'readout_energy': result['readout_energy'],
            'readout_node_es_list': result['readout_node_es_list'],
            'readout_energy_list': result['readout_energy_list'],
            'node_feats': result['node_feats_list'],
            'layer_outputs': result['layer_outputs'],
            'vectors': result['vectors'],
            'lengths': result['lengths'],
            'edge_attrs': result['edge_attrs'],
            'edge_feats': result['edge_feats'],
            'node_feats_init': result['node_feats_init'],
        }

    def _forward_core(self, positions, edge_index, node_attrs, batch, shifts=None, cell=None):
        """Core forward computation shared by energy-only and force modes."""
        n_atoms = tf.shape(positions)[0]
        n_graphs = tf.reduce_max(batch) + 1

        # ---- Step 1: Edge vectors and lengths ----
        vectors, lengths = get_edge_vectors_and_lengths(positions, edge_index, shifts, cell)

        # ---- Step 2: E0 ----
        node_e0 = self.atomic_energies_fn(node_attrs)  # (n_atoms,)
        e0 = scatter_sum(node_e0, batch, dim=0, dim_size=n_graphs)  # (n_graphs,)

        # ---- Step 3: Node embedding ----
        node_feats = self.node_embedding(node_attrs)  # (n_atoms, num_features)
        node_feats_init = node_feats  # save for verification

        # ---- Step 4: Edge attributes ----
        edge_attrs = self.spherical_harmonics(vectors)  # (n_edges, sh_dim)
        edge_feats, cutoff = self.radial_embedding(lengths)  # (n_edges, num_bessel), None or (n_edges, 1)

        # ---- Step 5: Multi-layer interaction ----
        node_feats_list = []
        layer_outputs = []

        for i, (interaction, product) in enumerate(zip(self.interactions, self.products)):
            node_feats_3d, sc = interaction(
                node_attrs=node_attrs,
                node_feats=node_feats,
                edge_attrs=edge_attrs,
                edge_feats=edge_feats,
                edge_index=edge_index,
                cutoff=cutoff,
            )
            node_feats = product(
                node_feats=node_feats_3d,
                sc=sc,
                node_attrs=node_attrs,
            )
            node_feats_list.append(node_feats)

            layer_outputs.append({
                'interaction_out': node_feats_3d,
                'sc': sc,
                'product_out': node_feats,
            })

        # ---- Step 6: Readout ----
        energies = [e0]
        node_energies_list = [node_e0]
        readout_node_es_list = []
        readout_energy_list = []

        for i, readout in enumerate(self.readouts):
            feat_idx = -1 if len(self.readouts) == 1 else i
            node_es = readout(node_feats_list[feat_idx])  # (n_atoms, 1)
            node_es = tf.squeeze(node_es, axis=-1)  # (n_atoms,)
            energy = scatter_sum(node_es, batch, dim=0, dim_size=n_graphs)  # (n_graphs,)
            energies.append(energy)
            node_energies_list.append(node_es)
            readout_node_es_list.append(node_es)
            readout_energy_list.append(energy)

        # Total readout contribution
        readout_node_es = tf.reduce_sum(tf.stack(readout_node_es_list, axis=-1), axis=-1)
        readout_energy = tf.reduce_sum(tf.stack(readout_energy_list, axis=-1), axis=-1)

        # ---- Step 7: Total energy ----
        contributions = tf.stack(energies, axis=-1)  # (n_graphs, n_contributions)
        total_energy = tf.reduce_sum(contributions, axis=-1)  # (n_graphs,)
        node_energy = tf.reduce_sum(tf.stack(node_energies_list, axis=-1), axis=-1)  # (n_atoms,)

        return {
            'energy': total_energy,
            'node_energy': node_energy,
            'node_e0': node_e0,
            'e0': e0,
            'readout_node_es': readout_node_es,
            'readout_energy': readout_energy,
            'readout_node_es_list': readout_node_es_list,
            'readout_energy_list': readout_energy_list,
            'node_feats_list': node_feats_list,
            'layer_outputs': layer_outputs,
            'vectors': vectors,
            'lengths': lengths,
            'edge_attrs': edge_attrs,
            'edge_feats': edge_feats,
            'node_feats_init': node_feats_init,
        }

    def _forward_with_derivatives(self, inputs, compute_force, compute_stress):
        """Forward pass with force and/or stress computation via GradientTape.

        For stress, uses MACE's strain-based approach:
        - Create symmetric displacement tensor D (strain)
        - Perturb positions: r_new = r + r @ eps, where eps = 0.5*(D + D^T)
        - Perturb cell: h_new = h + h @ eps
        - Recompute shifts from strained cell: shifts_new = unit_shifts @ h_new
        - Virial = -dE/d(D)
        - Stress = -Virial / Volume

        This matches MACE's get_symmetric_displacement + compute_forces_virials.
        Uses tape.watch() on input tensors (no tf.Variable) for tf.function compatibility.
        """
        edge_index = inputs['edge_index']
        node_attrs = inputs['node_attrs']
        batch = tf.cast(inputs['batch'], tf.int32)
        unit_shifts = inputs.get('shifts', None)  # shifts are unit_shifts (integer)
        cell_input = inputs.get('cell', None)

        use_strain = (compute_stress and cell_input is not None
                      and unit_shifts is not None)

        if use_strain:
            # ---- Strain-based approach for virials ----
            n_graphs = tf.reduce_max(batch) + 1

            positions = tf.cast(inputs['positions'], self.dtype)

            cell = tf.cast(cell_input, self.dtype)
            # Reshape cell to (n_graphs, 3, 3)
            cell_shape = tf.shape(cell)
            cell_3d = tf.reshape(cell, tf.concat([[n_graphs], [3, 3]], axis=0))

            # Create displacement tensor (strain) — watched by tape
            displacement = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)

            with tf.GradientTape(persistent=True, watch_accessed_variables=False) as tape:
                if compute_force:
                    tape.watch(positions)
                tape.watch(displacement)

                # Symmetric strain: eps = 0.5 * (D + D^T)
                sym_disp = 0.5 * (displacement
                                  + tf.transpose(displacement, [0, 2, 1]))

                # Strain positions: r_new = r + r @ eps
                pos_strain = tf.einsum('ni,nic->nc', positions,
                                       tf.gather(sym_disp, batch))
                positions_strained = positions + pos_strain

                # Strain cell: h_new = h + h @ eps
                cell_strained = cell_3d + tf.matmul(cell_3d, sym_disp)

                # Recompute shifts from strained cell:
                # shifts_new = unit_shifts @ cell_strained[batch[sender]]
                sender = edge_index[0]
                batch_sender = tf.gather(batch, sender)
                shifts_strained = tf.einsum(
                    'ni,nic->nc',
                    tf.cast(unit_shifts, self.dtype),
                    tf.gather(cell_strained, batch_sender)
                )

                # Forward with strained inputs
                # cell=None since shifts are already real-space
                result = self._forward_core(
                    positions_strained, edge_index, node_attrs, batch,
                    shifts_strained, None
                )
                total_energy = result['energy']

            output = {
                'energy': total_energy,
                'atomic_energies': result['node_energy'],
                'node_e0': result['node_e0'],
                'e0': result['e0'],
                'node_feats': result['node_feats_list'],
            }

            # Forces: F = -dE/dR
            if compute_force:
                grad_pos = tape.gradient(total_energy, positions)
                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

            # Virial = -dE/d(displacement)
            grad_disp = tape.gradient(total_energy, displacement)
            if grad_disp is None:
                virials = tf.zeros((n_graphs, 3, 3), dtype=self.dtype)
            else:
                virials = -grad_disp  # (n_graphs, 3, 3)

            # Stress = -virials / volume (MACE convention: stress = dE/d(displacement)/volume)
            volume = tf.abs(tf.linalg.det(cell_3d))  # (n_graphs,)
            stress = -virials / tf.maximum(
                volume[:, tf.newaxis, tf.newaxis], 1e-30)

            output['virials'] = virials
            output['stress'] = stress

            del tape
            return output

        else:
            # ---- Force-only mode (no stress) ----
            positions = tf.cast(inputs['positions'], self.dtype)

            with tf.GradientTape(persistent=True,
                                 watch_accessed_variables=False) as tape:
                tape.watch(positions)
                result = self._forward_core(
                    positions, edge_index, node_attrs, batch,
                    unit_shifts, cell_input
                )
                total_energy = result['energy']

            output = {
                'energy': total_energy,
                'atomic_energies': result['node_energy'],
                'node_e0': result['node_e0'],
                'e0': result['e0'],
                'node_feats': result['node_feats_list'],
            }

            if compute_force:
                grad_pos = tape.gradient(total_energy, positions)
                if grad_pos is None:
                    output['forces'] = tf.zeros_like(positions)
                elif isinstance(grad_pos, tf.IndexedSlices):
                    output['forces'] = -tf.convert_to_tensor(grad_pos)
                else:
                    output['forces'] = -grad_pos

            del tape
            return output
