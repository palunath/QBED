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
from qbed.builders.adapters import D2Builder, FableBuilder
from qbed.builders.svd_dilation import (
    SvdDilationBuilder,
    build_svd_dilation_block_encoding,
)
from qbed.builders.unitary_transform import (
    ErrorPropagationBound,
    UnitaryTransformDiagnostics,
    UnitaryTransformResult,
    transform_block_encoding,
)

__all__ = [
    "ApproximationReport",
    "D2Builder",
    "ErrorPropagationBound",
    "FableBuild",
    "FableBuilder",
    "FableDependencyError",
    "SvdDilationBuilder",
    "UnitaryTransformDiagnostics",
    "UnitaryTransformResult",
    "build_diagonal_block_encoding",
    "build_fable_block_encoding",
    "build_svd_dilation_block_encoding",
    "fable_package_version",
    "transform_block_encoding",
]
