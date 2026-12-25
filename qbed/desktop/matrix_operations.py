"""Matrix-workbench operations kept outside QBED's scientific builders."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from scipy.linalg import polar

from qbed.discovery import MatrixProperties, analyze_matrix


Operation = Literal[
    "add",
    "subtract",
    "multiply",
    "scale",
    "kronecker",
    "transpose",
    "adjoint",
    "inverse",
    "power",
    "commutator",
    "anticommutator",
    "svd",
    "qr",
    "diagonalize",
    "polar",
    "spectral",
]

_TWO_MATRIX_OPERATIONS = {
    "add",
    "subtract",
    "multiply",
    "kronecker",
    "commutator",
    "anticommutator",
}


@dataclass(frozen=True)
class MatrixOperationResult:
    """One operation's output matrix, decomposition components, and formula."""

    matrix: np.ndarray
    expression: str
    components: tuple[tuple[str, np.ndarray], ...] = ()
    notes: tuple[str, ...] = ()


def _matrix(value: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(value)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[1] == 0:
        raise ValueError(f"{name} must be a non-empty two-dimensional matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain real or complex numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        result = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain finite values representable as complex128.")
    with np.errstate(over="ignore", invalid="ignore"):
        restored = (
            result.real.astype(raw.dtype)
            if raw.dtype.kind in "iuf"
            else result.astype(raw.dtype)
        )
    if not np.array_equal(restored, raw):
        raise ValueError(f"Converting {name} to complex128 would change its values.")
    return result


def _require_square(matrix: np.ndarray, operation: str) -> None:
    if matrix.shape[0] != matrix.shape[1]:
        raise ValueError(f"{operation} requires a square matrix; got {matrix.shape}.")


def _require_same_shape(left: np.ndarray, right: np.ndarray, operation: str) -> None:
    if left.shape != right.shape:
        raise ValueError(
            f"{operation} requires equal shapes; got {left.shape} and {right.shape}."
        )


def _finite_result(result: np.ndarray, operation: str) -> np.ndarray:
    values = np.asarray(result, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise FloatingPointError(f"{operation} produced non-finite values.")
    return values


def _parse_scalar(value: complex | float | int | str) -> complex:
    try:
        scalar = complex(value.replace("i", "j") if isinstance(value, str) else value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Invalid scalar value: {value!r}.") from error
    if not math.isfinite(scalar.real) or not math.isfinite(scalar.imag):
        raise ValueError("The scalar must be finite.")
    return scalar


def execute_operation(
    operation: Operation,
    matrix_a: ArrayLike,
    matrix_b: ArrayLike | None = None,
    *,
    scalar: complex | float | int | str = 1.0,
    power: int = 2,
) -> MatrixOperationResult:
    """Run a named elementary operation or decomposition using NumPy/SciPy."""
    left = _matrix(matrix_a, "matrix_a")
    right = _matrix(matrix_b, "matrix_b") if matrix_b is not None else None
    if operation in _TWO_MATRIX_OPERATIONS and right is None:
        raise ValueError(f"{operation} requires a second matrix.")
    if operation not in _TWO_MATRIX_OPERATIONS and operation not in {
        "scale",
        "transpose",
        "adjoint",
        "inverse",
        "power",
        "svd",
        "qr",
        "diagonalize",
        "polar",
        "spectral",
    }:
        raise ValueError(f"Unsupported operation {operation!r}.")

    components: tuple[tuple[str, np.ndarray], ...] = ()
    notes: tuple[str, ...] = ()
    try:
        if operation == "add":
            _require_same_shape(left, right, "Addition")
            result, expression = left + right, "A + B"
        elif operation == "subtract":
            _require_same_shape(left, right, "Subtraction")
            result, expression = left - right, "A - B"
        elif operation == "multiply":
            if left.shape[1] != right.shape[0]:
                raise ValueError(
                    f"Matrix multiplication requires A.columns == B.rows; "
                    f"got {left.shape} and {right.shape}."
                )
            result, expression = left @ right, "A B"
        elif operation == "scale":
            factor = _parse_scalar(scalar)
            result, expression = factor * left, f"({factor}) A"
        elif operation == "kronecker":
            result, expression = np.kron(left, right), "A ⊗ B"
        elif operation == "transpose":
            result, expression = left.T, "Aᵀ"
        elif operation == "adjoint":
            result, expression = left.conj().T, "A†"
        elif operation == "inverse":
            _require_square(left, "Inverse")
            result, expression = np.linalg.inv(left), "A⁻¹"
        elif operation == "power":
            _require_square(left, "Integer power")
            if not isinstance(power, (int, np.integer)) or isinstance(
                power, (bool, np.bool_)
            ):
                raise TypeError("power must be an integer.")
            result, expression = np.linalg.matrix_power(left, int(power)), f"A^{power}"
        elif operation in ("commutator", "anticommutator"):
            _require_square(left, operation)
            _require_same_shape(left, right, operation)
            _require_square(right, operation)
            if operation == "commutator":
                result, expression = left @ right - right @ left, "[A, B] = AB - BA"
            else:
                result, expression = left @ right + right @ left, "{A, B} = AB + BA"
        elif operation == "svd":
            left_factor, singular_values, right_factor = np.linalg.svd(
                left, full_matrices=False
            )
            result = np.diag(singular_values).astype(np.complex128)
            expression = "Σ from A = U Σ V†"
            components = (
                ("U", left_factor),
                ("Σ", result),
                ("V†", right_factor),
            )
        elif operation == "qr":
            left_factor, right_factor = np.linalg.qr(left, mode="reduced")
            result, expression = right_factor, "R from A = QR"
            components = (("Q", left_factor), ("R", right_factor))
        elif operation == "diagonalize":
            _require_square(left, "Diagonalization")
            eigenvalues, eigenvectors = np.linalg.eig(left)
            result = np.diag(eigenvalues)
            expression = "D from A V = V D"
            residual = np.linalg.norm(
                left @ eigenvectors - eigenvectors @ result, ord=2
            )
            condition = float(np.linalg.cond(eigenvectors))
            notes = (
                f"Eigen-equation residual (2-norm): {residual:.6g}.",
                f"Eigenvector matrix condition number: {condition:.6g}.",
                "Numerical diagonalizability evidence is not an exact proof.",
            )
            components = (("V (eigenvectors)", eigenvectors),)
        elif operation == "polar":
            unitary_factor, positive_factor = polar(left)
            result, expression = positive_factor, "P from A = U P"
            components = (("U (polar factor)", unitary_factor), ("P", result))
        else:
            _require_square(left, "Spectral decomposition")
            residual = np.linalg.norm(left - left.conj().T, ord=2)
            tolerance = 1e-10 * max(1.0, float(np.linalg.norm(left, ord=2)))
            if residual > tolerance:
                raise ValueError(
                    "Spectral decomposition requires a Hermitian matrix within "
                    f"the numerical tolerance {tolerance:g}; residual {residual:g}."
                )
            eigenvalues, eigenvectors = np.linalg.eigh(left)
            result = np.diag(eigenvalues).astype(np.complex128)
            expression = "D from Hermitian A = V D V†"
            notes = (
                f"Hermiticity residual (2-norm): {residual:.6g}.",
                "Hermiticity and spectral properties were checked numerically.",
            )
            components = (("V (eigenvectors)", eigenvectors),)
    except np.linalg.LinAlgError as error:
        if operation == "inverse":
            raise ValueError("A is singular and cannot be inverted.") from error
        raise ValueError(f"{operation} failed numerically: {error}") from error

    return MatrixOperationResult(
        matrix=_finite_result(result, operation),
        expression=expression,
        components=tuple(
            (name, _finite_result(value, f"{operation} component {name}"))
            for name, value in components
        ),
        notes=notes,
    )


def inspect_matrix(
    matrix: ArrayLike, *, tolerance: float = 1e-10
) -> tuple[MatrixProperties, dict[str, object]]:
    """Combine QBED's existing analysis with additional NumPy diagnostics."""
    values = _matrix(matrix, "matrix")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative.")
    properties = analyze_matrix(values)
    diagnostics: dict[str, object] = {
        "shape": values.shape,
        "trace": np.trace(values) if values.shape[0] == values.shape[1] else None,
        "determinant": (
            np.linalg.det(values) if values.shape[0] == values.shape[1] else None
        ),
        "singular_values": np.linalg.svd(values, compute_uv=False),
        "tolerance": tolerance,
    }
    if values.shape[0] == values.shape[1]:
        eigenvalues, eigenvectors = np.linalg.eig(values)
        normal_residual = float(
            np.linalg.norm(values @ values.conj().T - values.conj().T @ values, ord=2)
        )
        scale = max(1.0, float(np.linalg.norm(values, ord=2)) ** 2)
        eigen_residual = float(
            np.linalg.norm(
                values @ eigenvectors - eigenvectors @ np.diag(eigenvalues), ord=2
            )
        )
        diagnostics.update(
            {
                "eigenvalues": eigenvalues,
                "eigenvectors": eigenvectors,
                "normality_residual_abs": normal_residual,
                "is_normal_within_tolerance": bool(
                    normal_residual <= tolerance * scale
                ),
                "diagonalizability_residual_abs": eigen_residual,
                "eigenvector_condition_number": float(np.linalg.cond(eigenvectors)),
                "numerical_diagonalizability_check": bool(
                    eigen_residual <= tolerance * scale
                    and np.linalg.matrix_rank(eigenvectors) == values.shape[0]
                ),
            }
        )
    return properties, diagnostics


def generate_matrix(
    kind: str, dimension: int, *, seed: int = 0
) -> np.ndarray:
    """Generate a bounded reproducible example matrix."""
    if (
        not isinstance(dimension, (int, np.integer))
        or isinstance(dimension, (bool, np.bool_))
        or not 1 <= dimension <= 128
    ):
        raise ValueError("dimension must be an integer between 1 and 128.")
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise TypeError("seed must be an integer.")
    rng = np.random.default_rng(int(seed))
    if kind == "identity":
        return np.eye(dimension, dtype=np.complex128)
    if kind == "zero":
        return np.zeros((dimension, dimension), dtype=np.complex128)
    if kind == "diagonal":
        return np.diag(rng.normal(size=dimension)).astype(np.complex128)
    random = (
        rng.normal(size=(dimension, dimension))
        + 1j * rng.normal(size=(dimension, dimension))
    ) / np.sqrt(2.0 * dimension)
    if kind == "random":
        return random.astype(np.complex128)
    if kind == "hermitian":
        return ((random + random.conj().T) / 2.0).astype(np.complex128)
    if kind == "unitary":
        unitary, _ = np.linalg.qr(random)
        return unitary.astype(np.complex128)
    if kind == "circulant":
        column = rng.normal(size=dimension) + 1j * rng.normal(size=dimension)
        indices = np.arange(dimension)
        return column[(indices[:, None] - indices[None, :]) % dimension]
    if kind == "sparse":
        mask = rng.random(size=(dimension, dimension)) < 0.2
        return np.where(mask, random, 0.0).astype(np.complex128)
    raise ValueError(f"Unknown generated matrix kind {kind!r}.")


__all__ = [
    "MatrixOperationResult",
    "execute_operation",
    "generate_matrix",
    "inspect_matrix",
]
