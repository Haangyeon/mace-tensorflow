"""
MACE-TF: Faithful TensorFlow Native MACE Reproduction
======================================================

A numerically-aligned TensorFlow 2.x implementation of MACE
(Multi-scale Atomic Cluster Expansion) for molecular dynamics.

This is a 1:1 faithful reproduction of PyTorch MACE, verified through
comprehensive module-by-module and end-to-end numerical alignment tests.

Key Features:
- Float64 precision throughout
- Energy, forces, and stress computation (GradientTape-based)
- SavedModel export with dynamic shapes
- PyTorch MACE checkpoint conversion
- extxyz data reading and neighbor list construction
- PBC (periodic boundary conditions) support

Module Structure:
- irreps: Irreducible representation data structure
- cg_coefficients: Clebsch-Gordan coefficient cache
- spherical_harmonics: Real spherical harmonics
- radial: BesselBasis, PolynomialCutoff, radial MLP
- layers: EquivariantLinear, TensorProduct layers
- symmetric_contraction: SymmetricContraction
- blocks: InteractionBlock, ProductBasisBlock
- model: MACEEnergyModel (complete forward pass)
- stress: Stress/virial computation utilities
- saved_model: SavedModel export
- converter: PyTorch MACE checkpoint converter
- data: extxyz reading and structure-to-input conversion
- neighbor: Neighbor list construction for PBC
- dynamics: Minimal MD utilities
"""

__version__ = "0.1.0"
__author__ = "MACE-TF Team"

# Core data structures
from tf_mace.irreps import Irrep, Irreps

# Mathematical operations
from tf_mace.spherical_harmonics import RealSphericalHarmonics
from tf_mace.cg_coefficients import CGCoefficientCache

# Neural network layers
from tf_mace.layers import (
    EquivariantLinear,
    FullTensorProduct,
    FullyConnectedTensorProduct,
)

# Symmetric contraction
from tf_mace.symmetric_contraction import SymmetricContraction

# Interaction and product blocks
from tf_mace.blocks import (
    RealAgnosticResidualInteractionBlock,
    EquivariantProductBasisBlock,
)

# Model
from tf_mace.model import MACEEnergyModel

# Utilities
from tf_mace.utils import (
    AtomicEnergiesBlock,
    LinearReadoutBlock,
    scatter_sum,
    normalize_vector,
    get_edge_vectors_and_lengths,
)

__all__ = [
    # Data structures
    "Irrep",
    "Irreps",
    # Math operations
    "RealSphericalHarmonics",
    "CGCoefficientCache",
    # Layers
    "EquivariantLinear",
    "FullTensorProduct",
    "FullyConnectedTensorProduct",
    "SymmetricContraction",
    # Blocks
    "RealAgnosticResidualInteractionBlock",
    "EquivariantProductBasisBlock",
    # Model
    "MACEEnergyModel",
    # Utils
    "AtomicEnergiesBlock",
    "LinearReadoutBlock",
    "scatter_sum",
    "normalize_vector",
    "get_edge_vectors_and_lengths",
]
