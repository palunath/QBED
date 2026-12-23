"""Matrix-property analysis and honest method-compatibility assessments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike


MethodStatus = Literal[
    "available", "experimental", "not_implemented", "incompatible"
]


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
    sparsity: float
    minimum_magnitude: float | None
    maximum_magnitude: float | None
    condition_number: float | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class MethodAssessment:
    """Compatibility status and its evidence for one construction method."""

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


def analyze_matrix(
    matrix: ArrayLike, *, max_dense_elements: int = 65_536
) -> MatrixProperties:
    """Analyze common properties without doing dense SVDs on large inputs."""
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[1] == 0:
        raise ValueError("The matrix must be a non-empty two-dimensional array.")
    if values.dtype.kind not in "iufc":
        raise TypeError("The matrix must contain numeric values.")
    if max_dense_elements < 1:
        raise ValueError("max_dense_elements must be positive.")

    values = np.asarray(values, dtype=np.complex128)
    finite = bool(np.all(np.isfinite(values)))
    count_nonzero = int(np.count_nonzero(values))
    sparsity = 1.0 - count_nonzero / values.size
    warnings: list[str] = []
    if not finite:
        warnings.append("Non-finite entries prevent numerical norm and rank analysis.")
        return MatrixProperties(
            shape=(int(values.shape[0]), int(values.shape[1])),
            finite=False,
            rank=None,
            spectral_norm=None,
            frobenius_norm=None,
            is_diagonal=None,
            is_hermitian=None,
            is_unitary=None,
            sparsity=sparsity,
            minimum_magnitude=None,
            maximum_magnitude=None,
            condition_number=None,
            warnings=tuple(warnings),
        )

    with np.errstate(over="ignore", invalid="ignore"):
        magnitudes = np.hypot(values.real, values.imag)
    if not np.all(np.isfinite(magnitudes)):
        warnings.append("A finite complex coefficient has an unrepresentable float64 modulus.")
        is_square = values.shape[0] == values.shape[1]
        return MatrixProperties(
            shape=(int(values.shape[0]), int(values.shape[1])),
            finite=True,
            rank=None,
            spectral_norm=None,
            frobenius_norm=None,
            is_diagonal=(
                bool(np.array_equal(values, np.diag(np.diag(values))))
                if is_square
                else None
            ),
            is_hermitian=(
                bool(np.array_equal(values, values.conj().T)) if is_square else None
            ),
            is_unitary=None,
            sparsity=sparsity,
            minimum_magnitude=None,
            maximum_magnitude=None,
            condition_number=None,
            warnings=tuple(warnings),
        )
    minimum_magnitude = float(np.min(magnitudes))
    maximum_magnitude = float(np.max(magnitudes))
    frobenius_norm = _scaled_frobenius_norm(values)
    if not np.isfinite(frobenius_norm):
        frobenius_norm = None
        warnings.append("The Frobenius norm exceeds float64 range.")
    rows, columns = values.shape
    is_square = rows == columns
    is_diagonal = (
        bool(np.array_equal(values, np.diag(np.diag(values)))) if is_square else None
    )
    is_hermitian = (
        bool(np.array_equal(values, values.conj().T)) if is_square else None
    )

    if values.size <= max_dense_elements:
        scaled_values = (
            values / maximum_magnitude if maximum_magnitude > 0.0 else values
        )
        singular_values = np.linalg.svd(scaled_values, compute_uv=False)
        rank_threshold = (
            max(rows, columns)
            * np.finfo(np.float64).eps
            * singular_values[0]
            if singular_values.size
            else 0.0
        )
        rank = int(np.count_nonzero(singular_values > rank_threshold))
        scaled_spectral_norm = (
            float(singular_values[0]) if singular_values.size else 0.0
        )
        spectral_norm_value = scaled_spectral_norm * maximum_magnitude
        if np.isfinite(spectral_norm_value):
            spectral_norm = float(spectral_norm_value)
        else:
            spectral_norm = None
            warnings.append("The spectral norm exceeds float64 range.")
        if is_square:
            if maximum_magnitude < 1.0 / np.finfo(np.float64).max:
                is_unitary = False
            else:
                is_unitary = bool(
                    np.allclose(
                        singular_values,
                        1.0 / maximum_magnitude,
                        atol=1e-10,
                        rtol=1e-10,
                    )
                )
        else:
            is_unitary = None
        condition_number = None
        if is_square and rank == rows and singular_values[-1] > 0.0:
            condition_value = float(singular_values[0] / singular_values[-1])
            if np.isfinite(condition_value):
                condition_number = condition_value
    else:
        rank = None
        spectral_norm = None
        is_unitary = None
        condition_number = None
        warnings.append(
            f"Dense rank, spectral norm, unitarity, and condition analysis skipped "
            f"above {max_dense_elements} elements."
        )

    return MatrixProperties(
        shape=(int(rows), int(columns)),
        finite=True,
        rank=rank,
        spectral_norm=spectral_norm,
        frobenius_norm=frobenius_norm,
        is_diagonal=is_diagonal,
        is_hermitian=is_hermitian,
        is_unitary=is_unitary,
        sparsity=sparsity,
        minimum_magnitude=minimum_magnitude,
        maximum_magnitude=maximum_magnitude,
        condition_number=condition_number,
        warnings=tuple(warnings),
    )


def assess_methods(properties: MatrixProperties) -> tuple[MethodAssessment, ...]:
    """Return only real implementation states; no hypothetical estimates."""
    if not properties.finite:
        d2_status: MethodStatus = "incompatible"
        d2_reason = "D2 requires finite matrix entries."
    elif properties.shape[0] != properties.shape[1]:
        d2_status = "incompatible"
        d2_reason = "D2 requires a square matrix."
    elif properties.is_diagonal is not True:
        d2_status = "incompatible"
        d2_reason = "D2 encodes diagonal matrices only."
    else:
        d2_status = "available"
        d2_reason = "D2 supports finite diagonal matrices with exact or explicit approximate mode."
    return (
        MethodAssessment("D2 diagonal", d2_status, d2_reason),
        MethodAssessment("D3 sparse", "not_implemented", "No D3 builder is implemented."),
        MethodAssessment(
            "D4 low-rank",
            "not_implemented",
            "No D4 builder is implemented.",
        ),
        MethodAssessment(
            "D5 Toeplitz",
            "not_implemented",
            "No D5 builder is implemented.",
        ),
        MethodAssessment(
            "D6 hybrid",
            "not_implemented",
            "No D6 builder is implemented.",
        ),
        MethodAssessment(
            "FABLE",
            "not_implemented",
            "No verified FABLE implementation is available in this project.",
        ),
    )


__all__ = [
    "MatrixProperties",
    "MethodAssessment",
    "analyze_matrix",
    "assess_methods",
]