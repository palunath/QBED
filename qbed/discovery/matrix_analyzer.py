"""Tolerance-explicit, memory-bounded matrix property analysis."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


MethodStatus = Literal[
    "available", "experimental", "not_implemented", "incompatible"
]


@dataclass(frozen=True)
class MatrixAnalysisConfig:
    """Numerical tolerances and work limits used during matrix inspection."""

    structural_atol: float = 1e-12
    structural_rtol: float = 1e-10
    rank_atol: float = 0.0
    rank_rtol: float = 1e-12
    max_dense_elements: int = 65_536
    max_structure_elements: int = 1_000_000

    def __post_init__(self) -> None:
        tolerances = (
            self.structural_atol,
            self.structural_rtol,
            self.rank_atol,
            self.rank_rtol,
        )
        if any(not math.isfinite(value) or value < 0.0 for value in tolerances):
            raise ValueError("Analysis tolerances must be finite and non-negative.")
        if self.max_dense_elements < 1:
            raise ValueError("max_dense_elements must be positive.")
        if self.max_structure_elements < 1:
            raise ValueError("max_structure_elements must be positive.")


@dataclass(frozen=True)
class CoefficientDistribution:
    """Summary statistics for coefficient magnitudes."""

    minimum: float | None
    maximum: float | None
    mean: float | None
    median: float | None
    standard_deviation: float | None
    percentiles: tuple[tuple[int, float], ...]


@dataclass(frozen=True)
class MatrixProperties:
    """Computed matrix facts; expensive values are ``None`` when skipped."""

    shape: tuple[int, int]
    finite: bool
    rank: int | None
    spectral_norm: float | None
    frobenius_norm: float | None
    is_diagonal: bool | None
    is_hermitian: bool | None
    is_unitary: bool | None
    sparsity: float | None
    minimum_magnitude: float | None
    maximum_magnitude: float | None
    condition_number: float | None
    is_symmetric: bool | None
    is_toeplitz: bool | None
    is_circulant: bool | None
    density: float | None
    numerical_zero_count: int | None
    exact_zero_count: int | None
    lower_bandwidth: int | None
    upper_bandwidth: int | None
    distinct_coefficient_count: int | None
    repeated_coefficient_count: int | None
    coefficient_distribution: CoefficientDistribution
    tolerances: tuple[tuple[str, float], ...]
    warnings: tuple[str, ...]
    is_exactly_diagonal: bool | None = None

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly summary."""
        return asdict(self)


@dataclass(frozen=True)
class MethodAssessment:
    """Backward-compatible method availability summary."""

    name: str
    status: MethodStatus
    reason: str


def _scaled_frobenius_norm(matrix: np.ndarray) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        magnitudes = np.hypot(matrix.real, matrix.imag)
    maximum = float(np.max(magnitudes)) if matrix.size else 0.0
    if maximum == 0.0:
        return 0.0
    return maximum * float(np.sqrt(np.sum((magnitudes / maximum) ** 2)))


def _allclose(
    left: np.ndarray, right: np.ndarray, *, atol: float, rtol: float
) -> bool:
    with np.errstate(over="ignore", invalid="ignore"):
        left_magnitude = np.hypot(left.real, left.imag)
        right_magnitude = np.hypot(right.real, right.imag)
    scale = max(
        float(np.max(left_magnitude, initial=0.0)),
        float(np.max(right_magnitude, initial=0.0)),
    )
    if not math.isfinite(scale):
        return False
    if scale <= 1.0:
        return bool(np.allclose(left, right, atol=atol, rtol=rtol, equal_nan=False))
    left_scaled = left.real / scale + 1j * (left.imag / scale)
    right_scaled = right.real / scale + 1j * (right.imag / scale)
    with np.errstate(over="ignore", invalid="ignore"):
        difference = np.hypot(
            (left_scaled - right_scaled).real,
            (left_scaled - right_scaled).imag,
        )
        reference = np.hypot(right_scaled.real, right_scaled.imag)
    return bool(np.all(difference <= (atol / scale) + rtol * reference))


def _is_toeplitz(matrix: np.ndarray, *, atol: float, rtol: float) -> bool:
    rows, columns = matrix.shape
    for offset in range(-(rows - 1), columns):
        diagonal = np.diagonal(matrix, offset=offset)
        if diagonal.size > 1 and not _allclose(
            diagonal, np.full(diagonal.shape, diagonal[0]), atol=atol, rtol=rtol
        ):
            return False
    return True


def _is_circulant(matrix: np.ndarray, *, atol: float, rtol: float) -> bool:
    first_row = matrix[0]
    for row_index, row in enumerate(matrix):
        if not _allclose(
            row, np.roll(first_row, row_index), atol=atol, rtol=rtol
        ):
            return False
    return True


def _empty_properties(
    shape: tuple[int, int],
    *,
    finite: bool,
    exact_zero_count: int,
    tolerances: tuple[tuple[str, float], ...],
    warnings: tuple[str, ...],
) -> MatrixProperties:
    return MatrixProperties(
        shape=shape,
        finite=finite,
        rank=None,
        spectral_norm=None,
        frobenius_norm=None,
        is_diagonal=None,
        is_exactly_diagonal=None,
        is_hermitian=None,
        is_unitary=None,
        sparsity=None,
        minimum_magnitude=None,
        maximum_magnitude=None,
        condition_number=None,
        is_symmetric=None,
        is_toeplitz=None,
        is_circulant=None,
        density=None,
        numerical_zero_count=None,
        exact_zero_count=exact_zero_count,
        lower_bandwidth=None,
        upper_bandwidth=None,
        distinct_coefficient_count=None,
        repeated_coefficient_count=None,
        coefficient_distribution=CoefficientDistribution(None, None, None, None, None, ()),
        tolerances=tolerances,
        warnings=warnings,
    )


def analyze_matrix(
    matrix: ArrayLike,
    *,
    config: MatrixAnalysisConfig | None = None,
    max_dense_elements: int | None = None,
) -> MatrixProperties:
    """Analyze common matrix properties under explicit tolerances.

    ``max_dense_elements`` remains available for compatibility with the first
    QBED analyzer API. New callers should use ``MatrixAnalysisConfig``.
    """
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("The matrix must be a non-empty two-dimensional array.")
    if values.dtype.kind not in "iufc":
        raise TypeError("The matrix must contain numeric values.")
    if config is not None and max_dense_elements is not None:
        raise ValueError("Specify config or max_dense_elements, not both.")
    if config is None:
        config = MatrixAnalysisConfig(
            max_dense_elements=(
                65_536 if max_dense_elements is None else max_dense_elements
            )
        )
    values = np.asarray(values, dtype=np.complex128)
    shape = (int(values.shape[0]), int(values.shape[1]))
    tolerances = (
        ("structural_atol", config.structural_atol),
        ("structural_rtol", config.structural_rtol),
        ("rank_atol", config.rank_atol),
        ("rank_rtol", config.rank_rtol),
    )
    exact_zero_count = int(values.size - np.count_nonzero(values))
    warnings: list[str] = []
    if not np.all(np.isfinite(values)):
        warnings.append("Non-finite entries prevent numerical property analysis.")
        return _empty_properties(
            shape,
            finite=False,
            exact_zero_count=exact_zero_count,
            tolerances=tolerances,
            warnings=tuple(warnings),
        )

    rows, columns = values.shape
    is_square = rows == columns
    is_exactly_diagonal = (
        bool(np.count_nonzero(values) == np.count_nonzero(np.diag(values)))
        if is_square
        else None
    )
    structural_atol = config.structural_atol
    structural_rtol = config.structural_rtol
    is_diagonal: bool | None = None
    is_symmetric: bool | None = None
    is_hermitian: bool | None = None
    is_toeplitz: bool | None = None
    is_circulant: bool | None = None
    structure_analysis_available = values.size <= config.max_structure_elements
    if is_square and structure_analysis_available:
        diagonal = np.diag(np.diag(values))
        is_diagonal = _allclose(
            values, diagonal, atol=structural_atol, rtol=structural_rtol
        )
        is_symmetric = _allclose(
            values, values.T, atol=structural_atol, rtol=structural_rtol
        )
        is_hermitian = _allclose(
            values, values.conj().T, atol=structural_atol, rtol=structural_rtol
        )

    with np.errstate(over="ignore", invalid="ignore"):
        magnitudes = np.hypot(values.real, values.imag)
    if not np.all(np.isfinite(magnitudes)):
        warnings.append(
            "A finite complex coefficient has an unrepresentable float64 modulus."
        )
        return _empty_properties(
            shape,
            finite=True,
            exact_zero_count=exact_zero_count,
            tolerances=tolerances,
            warnings=tuple(warnings),
        )
    if not structure_analysis_available:
        warnings.append(
            "Diagonal, symmetry, Hermitian, Toeplitz/circulant, bandwidth, and "
            "exact-repeat checks skipped above "
            f"{config.max_structure_elements} elements."
        )

    maximum_magnitude = float(np.max(magnitudes))
    threshold = structural_atol + structural_rtol * maximum_magnitude
    significant = magnitudes > threshold
    numerical_zero_count = int(values.size - np.count_nonzero(significant))
    density = float(np.count_nonzero(significant) / values.size)
    sparsity = 1.0 - density
    frobenius_norm = _scaled_frobenius_norm(values)
    if not np.isfinite(frobenius_norm):
        frobenius_norm = None
        warnings.append("The Frobenius norm exceeds float64 range.")

    minimum_magnitude = float(np.min(magnitudes))
    if structure_analysis_available:
        scaled_magnitudes = (
            magnitudes / maximum_magnitude if maximum_magnitude else magnitudes
        )
        scaled_percentiles = np.percentile(
            scaled_magnitudes, (25, 50, 75, 90, 99)
        )
        mean_magnitude = (
            maximum_magnitude * float(np.mean(scaled_magnitudes))
            if maximum_magnitude
            else 0.0
        )
        median_magnitude = (
            maximum_magnitude * float(np.median(scaled_magnitudes))
            if maximum_magnitude
            else 0.0
        )
        deviation = (
            maximum_magnitude * float(np.std(scaled_magnitudes))
            if maximum_magnitude
            else 0.0
        )
        if not np.isfinite(deviation):
            deviation = None
            warnings.append("Coefficient standard deviation exceeds float64 range.")
        distribution = CoefficientDistribution(
            minimum=minimum_magnitude,
            maximum=maximum_magnitude,
            mean=mean_magnitude,
            median=median_magnitude,
            standard_deviation=deviation,
            percentiles=tuple(
                (percentile, maximum_magnitude * float(value))
                for percentile, value in zip(
                    (25, 50, 75, 90, 99), scaled_percentiles, strict=True
                )
            ),
        )
    else:
        distribution = CoefficientDistribution(
            minimum=minimum_magnitude,
            maximum=maximum_magnitude,
            mean=None,
            median=None,
            standard_deviation=None,
            percentiles=(),
        )

    rank: int | None = None
    spectral_norm: float | None = None
    is_unitary: bool | None = None
    condition_number: float | None = None
    if values.size <= config.max_dense_elements:
        scaled = (
            values.real / maximum_magnitude + 1j * (values.imag / maximum_magnitude)
            if maximum_magnitude
            else values
        )
        singular_values = np.linalg.svd(scaled, compute_uv=False)
        largest = float(singular_values[0]) if singular_values.size else 0.0
        with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
            absolute_rank_threshold = (
                config.rank_atol / maximum_magnitude
                if maximum_magnitude
                else 0.0
            )
        rank_threshold = max(
            absolute_rank_threshold,
            config.rank_rtol * largest,
        )
        rank = int(np.count_nonzero(singular_values > rank_threshold))
        spectral_value = largest * maximum_magnitude
        if np.isfinite(spectral_value):
            spectral_norm = float(spectral_value)
        else:
            warnings.append("The spectral norm exceeds float64 range.")
        if is_square:
            if maximum_magnitude < 1.0 / np.finfo(np.float64).max:
                is_unitary = False
            else:
                is_unitary = bool(
                    np.allclose(
                        singular_values,
                        1.0 / maximum_magnitude,
                        atol=structural_atol,
                        rtol=structural_rtol,
                    )
                )
        if is_square and rank == rows and singular_values[-1] > 0.0:
            with np.errstate(over="ignore", divide="ignore", invalid="ignore"):
                condition = float(singular_values[0] / singular_values[-1])
            if np.isfinite(condition):
                condition_number = condition
    else:
        warnings.append(
            f"Dense rank, spectral norm, unitarity, and condition analysis skipped "
            f"above {config.max_dense_elements} elements."
        )

    lower_bandwidth: int | None = None
    upper_bandwidth: int | None = None
    distinct_count: int | None = None
    repeated_count: int | None = None
    if structure_analysis_available:
        if is_square:
            row_indices, column_indices = np.nonzero(significant)
            if row_indices.size:
                offsets = row_indices - column_indices
                lower_bandwidth = max(0, int(np.max(offsets)))
                upper_bandwidth = max(0, int(-np.min(offsets)))
            else:
                lower_bandwidth = 0
                upper_bandwidth = 0
            is_toeplitz = _is_toeplitz(
                values, atol=structural_atol, rtol=structural_rtol
            )
            is_circulant = _is_circulant(
                values, atol=structural_atol, rtol=structural_rtol
            )
        distinct_count = int(np.unique(values).size)
        repeated_count = int(values.size - distinct_count)
    return MatrixProperties(
        shape=shape,
        finite=True,
        rank=rank,
        spectral_norm=spectral_norm,
        frobenius_norm=frobenius_norm,
        is_diagonal=is_diagonal,
        is_exactly_diagonal=is_exactly_diagonal,
        is_hermitian=is_hermitian,
        is_unitary=is_unitary,
        sparsity=sparsity,
        minimum_magnitude=minimum_magnitude,
        maximum_magnitude=maximum_magnitude,
        condition_number=condition_number,
        is_symmetric=is_symmetric,
        is_toeplitz=is_toeplitz,
        is_circulant=is_circulant,
        density=density,
        numerical_zero_count=numerical_zero_count,
        exact_zero_count=exact_zero_count,
        lower_bandwidth=lower_bandwidth,
        upper_bandwidth=upper_bandwidth,
        distinct_coefficient_count=distinct_count,
        repeated_coefficient_count=repeated_count,
        coefficient_distribution=distribution,
        tolerances=tolerances,
        warnings=tuple(warnings),
    )


def assess_methods(properties: MatrixProperties) -> tuple[MethodAssessment, ...]:
    """Return coarse compatibility for legacy dashboard consumers."""
    from qbed.builders.fable_adapter import fable_package_version

    square_finite = properties.finite and properties.shape[0] == properties.shape[1]
    d2_status: MethodStatus
    if not square_finite:
        d2_status = "incompatible"
        d2_reason = "D2 requires a finite square matrix."
    elif properties.is_exactly_diagonal is not True:
        d2_status = "incompatible"
        d2_reason = "D2 requires exactly zero off-diagonal entries."
    else:
        d2_status = "available"
        d2_reason = "D2 accepts exactly diagonal matrices."

    fable_available = square_finite and fable_package_version() is not None
    fable_status: MethodStatus = (
        "available"
        if fable_available
        else "not_implemented"
        if square_finite
        else "incompatible"
    )
    fable_reason = (
        "The optional FABLE adapter accepts finite square matrices."
        if fable_available
        else "Install requirements-fable.txt to enable the optional FABLE adapter."
        if square_finite
        else "FABLE requires a finite square matrix."
    )
    assessments = [
        MethodAssessment("D2 diagonal", d2_status, d2_reason),
        MethodAssessment("FABLE", fable_status, fable_reason),
    ]
    for name in ("D3 sparse", "D4 low-rank", "D5 Toeplitz", "D6 hybrid"):
        assessments.append(
            MethodAssessment(name, "not_implemented", "No QBED builder is implemented.")
        )
    return tuple(assessments)


__all__ = [
    "CoefficientDistribution",
    "MatrixAnalysisConfig",
    "MatrixProperties",
    "MethodAssessment",
    "analyze_matrix",
    "assess_methods",
]
