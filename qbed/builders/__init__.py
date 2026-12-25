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
from qbed.builders.circulant_fourier import (
    CirculantBlockEncodingResult,
    CirculantDiagonalization,
    CirculantDiagnostics,
    CirculantResourceMetrics,
    CirculantValidation,
    build_circulant_block_encoding,
    build_circulant_block_encoding_from_column,
    build_fourier_circuit,
    circulant_eigenvalues,
    diagonalize_circulant,
    fourier_matrix,
    validate_circulant_matrix,
)

__all__ = [
    "ApproximationReport",
    "CirculantBlockEncodingResult",
    "CirculantDiagonalization",
    "CirculantDiagnostics",
    "CirculantResourceMetrics",
    "CirculantValidation",
    "D2Builder",
    "ErrorPropagationBound",
    "FableBuild",
    "FableBuilder",
    "FableDependencyError",
    "SvdDilationBuilder",
    "UnitaryTransformDiagnostics",
    "UnitaryTransformResult",
    "build_circulant_block_encoding",
    "build_circulant_block_encoding_from_column",
    "build_diagonal_block_encoding",
    "build_fable_block_encoding",
    "build_fourier_circuit",
    "build_svd_dilation_block_encoding",
    "circulant_eigenvalues",
    "diagonalize_circulant",
    "fable_package_version",
    "fourier_matrix",
    "transform_block_encoding",
    "validate_circulant_matrix",
]
