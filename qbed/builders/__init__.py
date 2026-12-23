"""Quantum block-encoding circuit builders."""

from qbed.builders.d2_diagonal import (
    ApproximationReport,
    build_diagonal_block_encoding,
)
from qbed.builders.fable_adapter import (
    FableBuild,
    FableDependencyError,
    build_fable_block_encoding,
    fable_package_version,
)

__all__ = [
    "ApproximationReport",
    "FableBuild",
    "FableDependencyError",
    "build_diagonal_block_encoding",
    "build_fable_block_encoding",
    "fable_package_version",
]
