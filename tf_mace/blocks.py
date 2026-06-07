"""
MACE Interaction Block and Product Basis Block
================================================

TF implementation of:
- RealAgnosticResidualInteractionBlock
- EquivariantProductBasisBlock
"""

import tensorflow as tf
from typing import Optional, Tuple, List, Union
from .irreps import Irrep, Irreps
from .layers import EquivariantLinear, FullyConnectedTensorProduct, TensorProductUVU
from .radial import E3nnFullyConnectedNet
from .symmetric_contraction import SymmetricContraction
from .irreps_tools import reshape_irreps, tp_out_irreps_with_instructions
from .utils import scatter_sum


class RealAgnosticResidualInteractionBlock(tf.keras.layers.Layer):
    """TF implementation of MACE RealAgnosticResidualInteractionBlock.

    Data flow:
    1. sc = skip_tp(node_feats, node_attrs)           # residual
    2. node_feats = linear_up(node_feats)              # up-projection
    3. tp_weights = conv_tp_weights(edge_feats)        # radial MLP
    4. mji = conv_tp(node_feats[sender], edge_attrs, tp_weights)  # equivariant message
    5. message = scatter_sum(mji, edge_index[1])       # aggregate
    6. message = linear(message) / avg_num_neighbors   # post-linear + normalize
    7. output = reshape_irreps(message)                # reshape for SC
    8. return (output, sc)
    """

    def __init__(
        self,
        node_attrs_irreps: Union[str, Irreps],
        node_feats_irreps: Union[str, Irreps],
        edge_attrs_irreps: Union[str, Irreps],
        edge_feats_irreps: Union[str, Irreps],
        target_irreps: Union[str, Irreps],
        hidden_irreps: Union[str, Irreps],
        avg_num_neighbors: float,
        edge_irreps: Optional[Union[str, Irreps]] = None,
        radial_MLP: Optional[List[int]] = None,
        tp_rank: Optional[int] = None,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.node_attrs_irreps = Irreps(node_attrs_irreps) if isinstance(node_attrs_irreps, str) else node_attrs_irreps
        self.node_feats_irreps = Irreps(node_feats_irreps) if isinstance(node_feats_irreps, str) else node_feats_irreps
        self.edge_attrs_irreps = Irreps(edge_attrs_irreps) if isinstance(edge_attrs_irreps, str) else edge_attrs_irreps
        self.edge_feats_irreps = Irreps(edge_feats_irreps) if isinstance(edge_feats_irreps, str) else edge_feats_irreps
        self.target_irreps = Irreps(target_irreps) if isinstance(target_irreps, str) else target_irreps
        self.hidden_irreps = Irreps(hidden_irreps) if isinstance(hidden_irreps, str) else hidden_irreps
        self.avg_num_neighbors_val = avg_num_neighbors

        if radial_MLP is None:
            radial_MLP = [64, 64, 64]
        self.radial_MLP = radial_MLP
        self.tp_rank = tp_rank

        if edge_irreps is None:
            edge_irreps = self.node_feats_irreps
        self.edge_irreps = Irreps(edge_irreps) if isinstance(edge_irreps, str) else edge_irreps

        # 1. linear_up: node_feats_irreps -> edge_irreps
        self.linear_up = EquivariantLinear(
            self.node_feats_irreps, self.edge_irreps, dtype=dtype
        )

        # 2. conv_tp: edge_irreps x edge_attrs_irreps -> irreps_mid (uvu mode)
        irreps_mid, instructions = tp_out_irreps_with_instructions(
            self.edge_irreps, self.edge_attrs_irreps, self.target_irreps
        )
        self.irreps_mid = irreps_mid
        self.conv_tp = TensorProductUVU(
            self.edge_irreps, self.edge_attrs_irreps, irreps_mid,
            instructions=instructions, dtype=dtype
        )

        # 3. conv_tp_weights: radial MLP (optionally low-rank)
        input_dim = self.edge_feats_irreps.num_irreps
        weight_numel = self.conv_tp.weight_numel

        if tp_rank is not None and tp_rank < weight_numel:
            # Low-rank: radial MLP outputs [rank], then multiply by B [rank, weight_numel]
            self.conv_tp_weights = E3nnFullyConnectedNet(
                [input_dim] + self.radial_MLP + [tp_rank],
                activation="silu", dtype=dtype
            )
            # Low-rank projection matrix: [rank, weight_numel]
            # Initialized from teacher's full-rank weights via SVD in distillation
            self.tp_rank_proj = self.add_weight(
                name='tp_rank_proj',
                shape=(tp_rank, weight_numel),
                initializer='glorot_uniform',
                dtype=dtype,
                trainable=True,
            )
        else:
            # Full-rank (original): radial MLP directly outputs [weight_numel]
            self.conv_tp_weights = E3nnFullyConnectedNet(
                [input_dim] + self.radial_MLP + [weight_numel],
                activation="silu", dtype=dtype
            )
            self.tp_rank_proj = None

        # 4. linear: irreps_mid -> irreps_out (= target_irreps)
        self.irreps_out = self.target_irreps
        self.linear = EquivariantLinear(
            irreps_mid, self.irreps_out, dtype=dtype
        )

        # 5. skip_tp: node_feats_irreps x node_attrs_irreps -> hidden_irreps
        # (Residual version: maps old node_feats to hidden space for skip connection)
        self.skip_tp = FullyConnectedTensorProduct(
            self.node_feats_irreps, self.node_attrs_irreps, self.hidden_irreps,
            dtype=dtype
        )

    def call(
        self,
        node_attrs: tf.Tensor,
        node_feats: tf.Tensor,
        edge_attrs: tf.Tensor,
        edge_feats: tf.Tensor,
        edge_index: tf.Tensor,
        cutoff: Optional[tf.Tensor] = None,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """
        Args:
            node_attrs: [n_nodes, node_attrs_dim] one-hot element types
            node_feats: [n_nodes, node_feats_dim] node features
            edge_attrs: [n_edges, edge_attrs_dim] spherical harmonics
            edge_feats: [n_edges, edge_feats_dim] radial embedding
            edge_index: [2, n_edges] (sender, receiver)
            cutoff: [n_edges, 1] optional cutoff values

        Returns:
            output: [n_nodes, num_features, total_dim] reshaped message
            sc: [n_nodes, hidden_irreps.dim] skip connection
        """
        # 1. Skip connection
        sc = self.skip_tp((node_feats, node_attrs))

        # 2. Up-projection
        node_feats_up = self.linear_up(node_feats)

        # 3. Radial MLP -> tp_weights
        if self.tp_rank_proj is not None:
            # Low-rank: a = MLP(edge_feats) [n_edges, rank], tp_weights = a @ B
            a = self.conv_tp_weights(edge_feats)
            tp_weights = a @ tf.cast(self.tp_rank_proj, self.dtype)
        else:
            # Full-rank: tp_weights = MLP(edge_feats) [n_edges, weight_numel]
            tp_weights = self.conv_tp_weights(edge_feats)
        if cutoff is not None:
            tp_weights = tp_weights * tf.cast(cutoff, self.dtype)

        # 4. Conv TP: per-edge message
        sender_feats = tf.gather(node_feats_up, edge_index[0])
        mji = self.conv_tp((sender_feats, edge_attrs), tp_weights=tp_weights)

        # 5. Scatter sum: aggregate per-edge messages to nodes
        n_nodes = tf.shape(node_feats)[0]
        message = scatter_sum(mji, edge_index[1], dim=0, dim_size=n_nodes)

        # 6. Post-linear + normalization
        message = self.linear(message) / tf.cast(self.avg_num_neighbors_val, self.dtype)

        # 7. Reshape for SC input
        output = reshape_irreps(message, self.irreps_out)

        return output, sc


class EquivariantProductBasisBlock(tf.keras.layers.Layer):
    """TF implementation of MACE EquivariantProductBasisBlock.

    Data flow:
    1. node_feats = SymmetricContraction(node_feats, node_attrs)
    2. if sc is not None: output = linear(node_feats) + sc
       else: output = linear(node_feats)
    """

    def __init__(
        self,
        node_feats_irreps: Union[str, Irreps],
        target_irreps: Union[str, Irreps],
        correlation: int,
        use_sc: bool = True,
        num_elements: int = 1,
        dtype=tf.float64,
        **kwargs
    ):
        super().__init__(dtype=dtype, **kwargs)

        self.use_sc = use_sc

        self.symmetric_contractions = SymmetricContraction(
            irreps_in=node_feats_irreps,
            irreps_out=target_irreps,
            correlation=correlation,
            num_elements=num_elements,
            dtype=dtype,
        )

        self.linear = EquivariantLinear(
            target_irreps, target_irreps, dtype=dtype
        )

    def call(
        self,
        node_feats: tf.Tensor,
        sc: Optional[tf.Tensor],
        node_attrs: tf.Tensor,
    ) -> tf.Tensor:
        """
        Args:
            node_feats: [n_nodes, num_features, total_dim] 3D features
            sc: [n_nodes, target_irreps.dim] skip connection or None
            node_attrs: [n_nodes, num_elements] one-hot element types

        Returns:
            output: [n_nodes, target_irreps.dim]
        """
        node_feats = self.symmetric_contractions(node_feats, node_attrs)

        if self.use_sc and sc is not None:
            return self.linear(node_feats) + sc
        return self.linear(node_feats)
