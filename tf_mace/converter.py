"""
MACE Checkpoint Converter: PyTorch → TensorFlow
==================================================

Converts a PyTorch MACE model checkpoint to TensorFlow MACE weights.

Supported input formats:
  1. .npz state_dict + .json config (recommended, no torch dependency)
  2. .model files (full pickled model, requires torch + mace env)
  3. .pt state_dict files (requires torch)

Usage:
    # From .npz + .json (recommended):
    from tf_mace.converter import convert_checkpoint
    model = convert_checkpoint("checkpoint_state_dict.npz",
                               config_path="checkpoint_config.json")

    # From .model file (requires torch):
    model = convert_checkpoint("model.model")

    # From .pt state_dict with manual config:
    model = convert_checkpoint("state_dict.pt", config={...})
"""

import os
import json
import numpy as np
import tensorflow as tf
from typing import Optional, Dict, Any

from tf_mace.model import MACEEnergyModel


def _load_npz_checkpoint(npz_path: str, config_path: Optional[str] = None):
    """Load checkpoint from .npz state_dict + .json config.

    This is the recommended format — no torch dependency needed.
    """
    sd = dict(np.load(npz_path, allow_pickle=True))

    config = {}
    if config_path and os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
        # Convert lists back to numpy arrays where needed
        if 'atomic_energies' in config:
            config['atomic_energies'] = np.array(config['atomic_energies'], dtype=np.float64)
        if 'correlation' in config and isinstance(config['correlation'], list):
            config['correlation'] = [int(c) for c in config['correlation']]

    return sd, config


def _load_pt_checkpoint(path: str):
    """Load a PyTorch checkpoint, returning (state_dict, config_dict).

    Supports:
      - .model files (full model object)
      - .pt files (state_dict only)
    """
    import torch

    obj = torch.load(path, map_location="cpu", weights_only=False)

    if isinstance(obj, dict) and "model" in obj:
        # Training checkpoint
        state_dict = obj["model"]
        config = {}
    elif isinstance(obj, dict) and "node_embedding.linear.weight" in obj:
        # Bare state_dict
        state_dict = obj
        config = {}
    else:
        # Full model object
        state_dict = obj.state_dict()
        config = _extract_config_from_model(obj)

    return {k: v.numpy() for k, v in state_dict.items()}, config


def _extract_config_from_model(model) -> dict:
    """Extract configuration from a loaded PyTorch MACE model object."""
    import e3nn.o3 as o3

    config = {}
    config["r_max"] = float(model.r_max)
    config["num_interactions"] = int(model.num_interactions)
    config["num_elements"] = int(model.node_embedding.linear.irreps_in.dim)
    config["hidden_irreps"] = str(model.products[0].linear.irreps_in)
    config["MLP_irreps"] = "16x0e"

    if hasattr(model.readouts[-1], 'linear_1'):
        config["MLP_irreps"] = str(model.readouts[-1].linear_1.irreps_out)

    config["correlation"] = [
        int(c.correlation)
        for c in model.products[0].symmetric_contractions.contractions
    ]
    config["atomic_energies"] = model.atomic_energies_fn.atomic_energies.numpy()
    config["avg_num_neighbors"] = float(model.interactions[0].avg_num_neighbors)
    config["num_bessel"] = int(model.radial_embedding.bessel_fn.bessel_weights.shape[0])
    config["num_polynomial_cutoff"] = int(model.radial_embedding.cutoff_fn.p)
    config["max_ell"] = int(model.spherical_harmonics.sh_degree)

    if hasattr(model.interactions[0].conv_tp_weights, 'hs'):
        config["radial_MLP"] = list(model.interactions[0].conv_tp_weights.hs[1:-1])
    else:
        config["radial_MLP"] = [64, 64, 64]

    if hasattr(model, 'scale_shift'):
        config["atomic_inter_scale"] = float(model.scale_shift.scale)
        config["atomic_inter_shift"] = float(model.scale_shift.shift)
    else:
        config["atomic_inter_scale"] = 1.0
        config["atomic_inter_shift"] = 0.0

    return config


def _infer_config_from_state_dict(sd: dict) -> dict:
    """Infer model configuration from state_dict keys and shapes."""
    config = {}

    if "r_max" in sd:
        config["r_max"] = float(sd["r_max"])
    if "num_interactions" in sd:
        config["num_interactions"] = int(sd["num_interactions"])
    if "node_embedding.linear.weight" in sd:
        config["num_elements"] = int(sd["node_embedding.linear.weight"].shape[0])
    if "radial_embedding.bessel_fn.bessel_weights" in sd:
        config["num_bessel"] = int(sd["radial_embedding.bessel_fn.bessel_weights"].shape[0])
    if "radial_embedding.cutoff_fn.p" in sd:
        config["num_polynomial_cutoff"] = int(sd["radial_embedding.cutoff_fn.p"])
    if "atomic_energies_fn.atomic_energies" in sd:
        config["atomic_energies"] = sd["atomic_energies_fn.atomic_energies"].flatten()
        config["num_elements"] = int(config["atomic_energies"].shape[0])

    return config


def convert_checkpoint(
    checkpoint_path: str,
    config: Optional[Dict[str, Any]] = None,
    config_path: Optional[str] = None,
    dtype: tf.DType = tf.float64,
    recompute: bool = False,
    force_chunk_size: Optional[int] = None,
    tp_rank: Optional[int] = None,
) -> MACEEnergyModel:
    """Convert a PyTorch MACE checkpoint to a TF MACEEnergyModel.

    Args:
        checkpoint_path: Path to .npz, .model, or .pt file
        config: Optional config dict (overrides extracted config)
        config_path: Optional path to .json config file (for .npz loading)
        dtype: TF dtype (default float64)
        recompute: If True, use tf.recompute_grad to trade compute for memory
        force_chunk_size: If set, compute forces in chunks of this size
        tp_rank: If set, use low-rank TP weights with this rank

    Returns:
        MACEEnergyModel with weights loaded from the checkpoint
    """
    # Load based on file format
    ext = os.path.splitext(checkpoint_path)[1].lower()

    if ext == '.npz':
        sd, extracted_config = _load_npz_checkpoint(checkpoint_path, config_path)
    elif ext in ('.pt', '.model'):
        sd, extracted_config = _load_pt_checkpoint(checkpoint_path)
    else:
        raise ValueError(f"Unsupported checkpoint format: {ext}")

    # Merge configs: explicit config overrides extracted
    if config is not None:
        extracted_config.update(config)
    cfg = extracted_config

    # Infer missing config from state_dict
    inferred = _infer_config_from_state_dict(sd)
    for k, v in inferred.items():
        if k not in cfg:
            cfg[k] = v

    # Required config keys
    required_keys = [
        "r_max", "num_bessel", "num_polynomial_cutoff", "max_ell",
        "num_interactions", "num_elements", "hidden_irreps", "correlation",
        "atomic_energies", "avg_num_neighbors",
    ]
    missing = [k for k in required_keys if k not in cfg]
    if missing:
        raise ValueError(
            f"Missing config keys: {missing}. "
            f"Provide them via config parameter or config_path."
        )

    # Create TF model
    model = MACEEnergyModel(
        r_max=cfg["r_max"],
        num_bessel=cfg["num_bessel"],
        num_polynomial_cutoff=cfg["num_polynomial_cutoff"],
        max_ell=cfg["max_ell"],
        num_interactions=cfg["num_interactions"],
        num_elements=cfg["num_elements"],
        hidden_irreps=cfg["hidden_irreps"],
        correlation=cfg["correlation"],
        atomic_energies=cfg["atomic_energies"],
        avg_num_neighbors=cfg["avg_num_neighbors"],
        radial_MLP=cfg.get("radial_MLP", [64, 64, 64]),
        apply_cutoff=cfg.get("apply_cutoff", True),
        use_last_readout_only=cfg.get("use_last_readout_only", False),
        recompute=recompute,
        force_chunk_size=force_chunk_size,
        tp_rank=tp_rank,
        dtype=dtype,
    )

    # Load weights from state_dict
    _load_state_dict(model, sd)

    return model


def _load_state_dict(model: MACEEnergyModel, sd: dict):
    """Load PyTorch state_dict into TF model.

    Args:
        model: TF MACEEnergyModel
        sd: dict of {key: numpy_array} from PT state_dict
    """
    # 1. Node embedding
    if "node_embedding.linear.weight" in sd:
        model.node_embedding.linear.weight.assign(
            sd["node_embedding.linear.weight"].astype(np.float64)
        )

    # 2. Interactions
    for i, interaction in enumerate(model.interactions):
        prefix = f"interactions.{i}"

        # linear_up
        key = f"{prefix}.linear_up.weight"
        if key in sd:
            interaction.linear_up.weight.assign(sd[key].astype(np.float64))

        key = f"{prefix}.linear_up.bias"
        if key in sd and sd[key].size > 0 and interaction.linear_up.use_bias:
            interaction.linear_up.bias.assign(sd[key].astype(np.float64))

        # conv_tp_weights (radial MLP)
        layer_idx = 0
        while f"{prefix}.conv_tp_weights.layer{layer_idx}.weight" in sd:
            key = f"{prefix}.conv_tp_weights.layer{layer_idx}.weight"
            teacher_weight = sd[key].astype(np.float64)

            if interaction.tp_rank_proj is not None:
                # Low-rank mode: check if this is the last layer
                n_layers = len(interaction.conv_tp_weights.layer_weights)
                if layer_idx == n_layers - 1:
                    # Last layer: teacher has shape [h, weight_numel],
                    # student has shape [h, rank]. Initialize via SVD.
                    # Also initialize tp_rank_proj from SVD.
                    U, S, Vt = np.linalg.svd(teacher_weight, full_matrices=False)
                    rank = interaction.tp_rank_proj.shape[0]
                    # Student last layer: U[:, :rank] * S[:rank]
                    student_last = (U[:, :rank] * S[:rank]).astype(np.float64)
                    interaction.conv_tp_weights.layer_weights[layer_idx].assign(
                        student_last
                    )
                    # tp_rank_proj: Vt[:rank, :]
                    interaction.tp_rank_proj.assign(Vt[:rank, :].astype(np.float64))
                else:
                    # Non-last layers: same shape, load directly
                    interaction.conv_tp_weights.layer_weights[layer_idx].assign(
                        teacher_weight
                    )
            else:
                # Full-rank: load directly
                interaction.conv_tp_weights.layer_weights[layer_idx].assign(
                    teacher_weight
                )
            layer_idx += 1

        # linear
        key = f"{prefix}.linear.weight"
        if key in sd:
            interaction.linear.weight.assign(sd[key].astype(np.float64))

        key = f"{prefix}.linear.bias"
        if key in sd and sd[key].size > 0 and interaction.linear.use_bias:
            interaction.linear.bias.assign(sd[key].astype(np.float64))

        # skip_tp (FCTP — flat weight)
        key = f"{prefix}.skip_tp.weight"
        if key in sd:
            interaction.skip_tp.set_weights_from_flat(
                sd[key].astype(np.float64)
            )

    # 3. Products
    for i, product in enumerate(model.products):
        prefix = f"products.{i}"

        # Symmetric contractions
        sc_prefix = f"{prefix}.symmetric_contractions"
        for j, contraction in enumerate(product.symmetric_contractions.contractions):
            c_prefix = f"{sc_prefix}.contractions.{j}"

            # U_matrices
            for nu in range(1, contraction.correlation + 1):
                key = f"{c_prefix}.U_matrix_{nu}"
                if key in sd:
                    contraction.set_U_matrix(nu, sd[key])

            # weights_max
            key = f"{c_prefix}.weights_max"
            if key in sd:
                weights_max = sd[key]
                # Check if zeroed
                zeroed_key = f"{c_prefix}.weights_max_zeroed"
                if zeroed_key in sd and bool(sd[zeroed_key]):
                    weights_max = np.zeros_like(weights_max)

                # weights_list
                weights_list = []
                k = 0
                while f"{c_prefix}.weights.{k}" in sd:
                    w = sd[f"{c_prefix}.weights.{k}"]
                    zeroed_w_key = f"{c_prefix}.weights_{k}_zeroed"
                    if zeroed_w_key in sd and bool(sd[zeroed_w_key]):
                        w = np.zeros_like(w)
                    weights_list.append(w)
                    k += 1

                contraction.set_weights_from_numpy(weights_max, weights_list)

        # Product linear
        key = f"{prefix}.linear.weight"
        if key in sd:
            product.linear.weight.assign(sd[key].astype(np.float64))

        key = f"{prefix}.linear.bias"
        if key in sd and sd[key].size > 0 and product.linear.use_bias:
            product.linear.bias.assign(sd[key].astype(np.float64))

    # 4. Readouts
    for i, readout in enumerate(model.readouts):
        prefix = f"readouts.{i}"

        is_nonlinear = hasattr(readout, 'linear_1')

        if is_nonlinear:
            for ln in ['linear_1', 'linear_2']:
                key = f"{prefix}.{ln}.weight"
                if key in sd:
                    getattr(readout, ln).weight.assign(sd[key].astype(np.float64))
                key = f"{prefix}.{ln}.bias"
                if key in sd and sd[key].size > 0 and getattr(readout, ln).use_bias:
                    getattr(readout, ln).bias.assign(sd[key].astype(np.float64))
        else:
            key = f"{prefix}.linear.weight"
            if key in sd:
                readout.linear.weight.assign(sd[key].astype(np.float64))
            key = f"{prefix}.linear.bias"
            if key in sd and sd[key].size > 0 and readout.linear.use_bias:
                readout.linear.bias.assign(sd[key].astype(np.float64))

    # 5. Radial embedding — deterministic, no need to load
    # bessel_weights = pi / r_max * linspace(1, num_basis, num_basis)
    # cutoff p is set from config
    # These are computed identically in TF and PT, so no loading needed.

    # 6. Atomic energies — set from config, no need to load
    # atomic_energies are provided via config and set in model __init__
