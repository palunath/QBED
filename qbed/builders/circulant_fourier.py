"""Fourier-diagonalized block encodings for exactly circulant matrices."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import importlib.metadata
import math
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import QFTGate
from qiskit.quantum_info import Operator

from qbed.builders.adapters import D2Builder
from qbed.builders.unitary_transform import ErrorPropagationBound
from qbed.core import BlockEncoding
from qbed.verifier import VerificationReport, verify_block_encoding


_MAX_DENSE_VERIFICATION_QUBITS = 9
_RESULT_STATUS = Literal["verified_within_tolerance", "failed"]


@dataclass(frozen=True)
class CirculantValidation:
    """Numerical diagnostics for the strict circulant structure check."""

    dimension: int
    exact_circulant: bool
    within_tolerance: bool
    tolerance_abs: float
    residual_spectral_norm_abs: float
    first_column: tuple[complex, ...]


@dataclass(frozen=True)
class CirculantDiagonalization:
    """Fourier data and float64 residuals for a circulant matrix."""

    classical_preprocessing_seconds: float
    first_column: tuple[complex, ...]
    circulant_matrix: np.ndarray
    fourier_matrix: np.ndarray
    eigenvalues: np.ndarray
    singular_values: np.ndarray
    spectral_norm_fourier: float
    spectral_norm_direct: float
    diagonalization_error_abs: float
    reconstruction_error_abs: float
    fourier_unitarity_error: float


@dataclass(frozen=True)
class CirculantResourceMetrics:
    """Source/transpiled gate costs and the exact transpilation settings."""

    source_gate_counts: tuple[tuple[str, int], ...]
    transpiled_gate_counts: tuple[tuple[str, int], ...]
    source_depth: int
    transpiled_depth: int
    source_two_qubit_depth: int
    transpiled_two_qubit_depth: int
    source_size: int
    transpiled_size: int
    classical_preprocessing_seconds: float
    fourier_synthesis_and_check_seconds: float
    d2_construction_seconds: float
    circuit_composition_seconds: float
    construction_seconds: float
    transpilation_seconds: float
    basis_gates: tuple[str, ...]
    optimization_level: int
    seed_transpiler: int


@dataclass(frozen=True)
class CirculantDiagnostics:
    """Measured E8.3 errors and a conditional, non-certified estimate.

    ``_abs`` block/matrix errors are measured in matrix units; unitary
    synthesis errors are dimensionless operator-norm residuals.
    ``_alpha_normalized`` block errors are divided by the unchanged
    block-encoding normalization. All residuals are numerical measurements.
    ``conditional_error_bound`` is an algebraic propagation formula whose
    float64 inputs and assumptions are recorded; it is not a certified
    floating-point upper bound.
    """

    dimension: int
    alpha_min: float
    alpha: float
    first_column_sha256: str
    fourier_forward_unitarity_error: float
    fourier_inverse_unitarity_error: float
    source_unitarity_error: float
    final_unitarity_error: float
    transpiled_unitarity_error: float
    fourier_forward_synthesis_error_abs: float
    fourier_inverse_synthesis_error_abs: float
    diagonalization_error_abs: float
    diagonalization_reconstruction_error_abs: float
    source_encoding_error_abs: float
    source_encoding_error_alpha_normalized: float
    source_error_bound_abs: float | None
    source_error_bound_alpha_normalized: float | None
    source_block_norm: float
    final_block_error_abs: float
    final_block_error_alpha_normalized: float
    composition_error_abs: float
    composition_error_alpha_normalized: float
    transpiled_block_error_abs: float
    transpiled_block_error_alpha_normalized: float
    conditional_error_bound: ErrorPropagationBound
    global_phase_ignored: bool = False


@dataclass(frozen=True)
class CirculantBlockEncodingResult:
    """Constructed encoding, intermediate stages, and independent checks."""

    encoding: BlockEncoding
    diagonal_encoding: BlockEncoding
    diagonalization: CirculantDiagonalization
    fourier_circuit: QuantumCircuit
    inverse_fourier_circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit
    source_verification: VerificationReport
    final_verification: VerificationReport
    transpiled_verification: VerificationReport
    diagnostics: CirculantDiagnostics
    resources: CirculantResourceMetrics
    status: _RESULT_STATUS


def _validated_matrix(matrix: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain real or complex numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            f"{name} must contain finite values representable as complex128."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        restored = (
            values.real.astype(raw.dtype)
            if raw.dtype.kind in "iuf"
            else values.astype(raw.dtype)
        )
    if not np.array_equal(restored, raw):
        raise ValueError(f"Converting {name} to complex128 would change its values.")
    if not np.all(np.isfinite(np.hypot(values.real, values.imag))):
        raise OverflowError(f"A coefficient in {name} exceeds float64 magnitude.")
    return values


def _validated_column(first_column: ArrayLike) -> np.ndarray:
    raw = np.asarray(first_column)
    if raw.ndim != 1 or raw.size == 0:
        raise ValueError("first_column must be a non-empty one-dimensional array.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("first_column must contain real or complex numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError(
            "first_column must contain finite values representable as complex128."
        )
    with np.errstate(over="ignore", invalid="ignore"):
        restored = (
            values.real.astype(raw.dtype)
            if raw.dtype.kind in "iuf"
            else values.astype(raw.dtype)
        )
    if not np.array_equal(restored, raw):
        raise ValueError(
            "Converting first_column to complex128 would change its values."
        )
    if not np.all(np.isfinite(np.hypot(values.real, values.imag))):
        raise OverflowError("A first-column coefficient exceeds float64 magnitude.")
    return values


def _validate_power_of_two_dimension(dimension: int) -> None:
    if dimension < 1 or dimension & (dimension - 1):
        raise ValueError("The circulant dimension must be a positive power of two.")


def _validate_tolerance(name: str, value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return float(value)


def _validate_dense_limit(max_dense_qubits: int) -> int:
    if (
        not isinstance(max_dense_qubits, (int, np.integer))
        or isinstance(max_dense_qubits, (bool, np.bool_))
        or not 1 <= max_dense_qubits <= _MAX_DENSE_VERIFICATION_QUBITS
    ):
        raise ValueError(
            f"max_dense_qubits must be an integer in [1, "
            f"{_MAX_DENSE_VERIFICATION_QUBITS}]."
        )
    return int(max_dense_qubits)


def _circulant_from_column(first_column: np.ndarray) -> np.ndarray:
    indices = np.arange(first_column.size)
    return first_column[(indices[:, None] - indices[None, :]) % first_column.size]


def _spectral_norm(matrix: np.ndarray, name: str) -> float:
    with np.errstate(over="ignore", invalid="ignore"):
        result = float(np.linalg.norm(matrix, ord=2))
    if not math.isfinite(result):
        raise FloatingPointError(f"{name} spectral norm is not finite in float64.")
    return result


def validate_circulant_matrix(
    matrix: ArrayLike, *, tolerance: float = 0.0
) -> CirculantValidation:
    """Check ``C[j,k] == c[(j-k) mod N]`` without modifying the input.

    ``exact_circulant`` uses exact elementwise equality. ``tolerance`` only
    classifies the measured spectral-norm residual; it never makes an
    approximately circulant matrix eligible for an exact construction.
    """
    tolerance = _validate_tolerance("tolerance", tolerance)
    values = _validated_matrix(matrix, "matrix")
    _validate_power_of_two_dimension(values.shape[0])
    first_column = values[:, 0].copy()
    expected = _circulant_from_column(first_column)
    with np.errstate(over="ignore", invalid="ignore"):
        residual = values - expected
        residual_norm = float(np.linalg.norm(residual, ord=2))
    if not math.isfinite(residual_norm):
        raise FloatingPointError(
            "Circulant structure residual is not finite in float64."
        )
    exact = bool(np.array_equal(values, expected))
    return CirculantValidation(
        dimension=int(values.shape[0]),
        exact_circulant=exact,
        within_tolerance=bool(residual_norm <= tolerance),
        tolerance_abs=tolerance,
        residual_spectral_norm_abs=residual_norm,
        first_column=tuple(complex(value) for value in first_column),
    )


def circulant_eigenvalues(first_column: ArrayLike) -> np.ndarray:
    """Return ``fft(c)`` for the convention ``C[j,k] = c[(j-k) mod N]``."""
    column = _validated_column(first_column)
    _validate_power_of_two_dimension(int(column.size))
    with np.errstate(over="ignore", invalid="ignore"):
        eigenvalues = np.fft.fft(column)
    if not np.all(np.isfinite(eigenvalues)):
        raise FloatingPointError("The FFT eigenvalues are not finite in float64.")
    return np.asarray(eigenvalues, dtype=np.complex128)


def fourier_matrix(dimension: int) -> np.ndarray:
    """Return ``F[j,k] = exp(-2*pi*i*j*k/N) / sqrt(N)``."""
    if not isinstance(dimension, (int, np.integer)) or isinstance(
        dimension, (bool, np.bool_)
    ):
        raise TypeError("dimension must be an integer.")
    dimension = int(dimension)
    _validate_power_of_two_dimension(dimension)
    indices = np.arange(dimension, dtype=np.float64)
    return np.exp(
        (-2j * np.pi / dimension) * np.outer(indices, indices)
    ) / np.sqrt(dimension)


def diagonalize_circulant(matrix: ArrayLike) -> CirculantDiagonalization:
    """Numerically verify Fourier diagonalization of an exactly circulant matrix."""
    preprocessing_started = perf_counter()
    values = _validated_matrix(matrix, "matrix")
    validation = validate_circulant_matrix(values)
    if not validation.exact_circulant:
        raise ValueError(
            "matrix must be exactly circulant; a tolerance does not authorize "
            "projection onto a circulant matrix."
        )
    column = np.asarray(validation.first_column, dtype=np.complex128)
    eigenvalues = circulant_eigenvalues(column)
    fourier = fourier_matrix(int(values.shape[0]))
    identity = np.eye(values.shape[0], dtype=np.complex128)
    diagonal = np.diag(eigenvalues)
    diagonalization_error = _spectral_norm(
        fourier @ values @ fourier.conj().T - diagonal,
        "Fourier diagonalization residual",
    )
    reconstruction_error = _spectral_norm(
        fourier.conj().T @ diagonal @ fourier - values,
        "Fourier reconstruction residual",
    )
    unitarity_error = _spectral_norm(
        fourier.conj().T @ fourier - identity,
        "Fourier unitarity residual",
    )
    magnitudes = np.hypot(eigenvalues.real, eigenvalues.imag)
    if not np.all(np.isfinite(magnitudes)):
        raise OverflowError("An eigenvalue magnitude exceeds float64 range.")
    direct_norm = _spectral_norm(values, "Circulant matrix")
    return CirculantDiagonalization(
        classical_preprocessing_seconds=perf_counter() - preprocessing_started,
        first_column=validation.first_column,
        circulant_matrix=values.copy(),
        fourier_matrix=fourier,
        eigenvalues=eigenvalues,
        singular_values=np.sort(magnitudes)[::-1],
        spectral_norm_fourier=float(np.max(magnitudes)),
        spectral_norm_direct=direct_norm,
        diagonalization_error_abs=diagonalization_error,
        reconstruction_error_abs=reconstruction_error,
        fourier_unitarity_error=unitarity_error,
    )


def build_fourier_circuit(num_qubits: int) -> QuantumCircuit:
    """Synthesize the explicitly signed forward DFT using Qiskit's QFTGate.

    The inverse gate is used because Qiskit's QFTGate matrix is ``F†`` under
    the convention used here. This choice is checked against ``fourier_matrix``
    by the builder and its tests, not inferred from the gate's name.
    """
    if not isinstance(num_qubits, (int, np.integer)) or isinstance(
        num_qubits, (bool, np.bool_)
    ):
        raise TypeError("num_qubits must be an integer.")
    if num_qubits < 0:
        raise ValueError("num_qubits must be non-negative.")
    if num_qubits == 0:
        return QuantumCircuit()
    circuit = QuantumCircuit(int(num_qubits), name="fourier")
    circuit.append(QFTGate(int(num_qubits)).inverse(), circuit.qubits)
    return circuit.decompose(reps=1)


def _operator(circuit: QuantumCircuit) -> np.ndarray:
    if getattr(circuit, "layout", None) is not None:
        return Operator.from_circuit(circuit).data
    return Operator(circuit).data


def _gate_counts(circuit: QuantumCircuit) -> tuple[tuple[str, int], ...]:
    return tuple(
        sorted((str(name), int(count)) for name, count in circuit.count_ops().items())
    )


def _two_qubit_depth(circuit: QuantumCircuit) -> int:
    return circuit.depth(
        filter_function=lambda instruction: len(instruction.qubits) == 2
    )


def _column_sha256(column: np.ndarray) -> str:
    canonical = np.asarray(column, dtype=np.dtype("<c16"), order="C")
    digest = hashlib.sha256()
    digest.update(f"{canonical.shape}:{canonical.dtype.str}\0".encode("ascii"))
    digest.update(canonical.tobytes(order="C"))
    return digest.hexdigest()


def _qbed_git_commit() -> str | None:
    from qbed.experiments.comparison_store import _qbed_git_commit as read_commit

    return read_commit()


def _block_error(report: VerificationReport) -> float:
    if report.status == "impossible" or report.block_error is None:
        raise RuntimeError("Dense block verification was not available.")
    return report.block_error


def _make_encoding(
    column: np.ndarray,
    diagonalization: CirculantDiagonalization,
    *,
    diagonal_mode: Literal["exact", "approximate"],
    diagonal_tolerance: float,
    rotation_tolerance: float,
    verification_tolerance: float,
    max_dense_qubits: int,
    transpile_basis_gates: tuple[str, ...],
    transpile_optimization_level: int,
    seed_transpiler: int,
) -> CirculantBlockEncodingResult:
    construction_started = perf_counter()
    dimension = int(column.size)
    num_system_qubits = dimension.bit_length() - 1
    if num_system_qubits + 1 > max_dense_qubits:
        raise ValueError(
            f"E8.3 dense verification needs {num_system_qubits + 1} qubits; "
            f"the configured limit is {max_dense_qubits}."
        )

    fourier_started = perf_counter()
    fourier = build_fourier_circuit(num_system_qubits)
    inverse_fourier = fourier.inverse()
    expected_fourier = fourier_matrix(dimension)
    forward_unitary = _operator(fourier)
    inverse_unitary = _operator(inverse_fourier)
    identity = np.eye(dimension, dtype=np.complex128)
    forward_unitarity_error = _spectral_norm(
        forward_unitary.conj().T @ forward_unitary - identity,
        "Synthesized forward Fourier unitarity residual",
    )
    inverse_unitarity_error = _spectral_norm(
        inverse_unitary.conj().T @ inverse_unitary - identity,
        "Synthesized inverse Fourier unitarity residual",
    )
    forward_synthesis_error = _spectral_norm(
        forward_unitary - expected_fourier,
        "Forward Fourier synthesis residual",
    )
    inverse_synthesis_error = _spectral_norm(
        inverse_unitary - expected_fourier.conj().T,
        "Inverse Fourier synthesis residual",
    )
    fourier_synthesis_seconds = perf_counter() - fourier_started

    d2_started = perf_counter()
    diagonal_encoding = D2Builder().build(
        np.diag(diagonalization.eigenvalues),
        mode=diagonal_mode,
        tolerance=diagonal_tolerance,
        rotation_tolerance=rotation_tolerance,
    )
    d2_construction_seconds = perf_counter() - d2_started
    expected_system = tuple(range(num_system_qubits))
    if (
        diagonal_encoding.system_qubits != expected_system
        or diagonal_encoding.ancilla_qubits != (num_system_qubits,)
        or diagonal_encoding.circuit.num_qubits != num_system_qubits + 1
        or diagonal_encoding.input_shape != (dimension, dimension)
        or getattr(diagonal_encoding.circuit, "layout", None) is not None
    ):
        raise ValueError(
            "D2's register partition or matrix dimension is incompatible with "
            "the Fourier system register; refusing to pad or reorder implicitly."
        )

    source_verification = verify_block_encoding(
        diagonal_encoding.circuit,
        np.diag(diagonalization.eigenvalues),
        diagonal_encoding.alpha,
        system_qubits=diagonal_encoding.system_qubits,
        ancilla_qubits=diagonal_encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=diagonal_encoding.error_bound,
        max_dense_qubits=max_dense_qubits,
    )
    source_error_abs = _block_error(source_verification)
    if source_verification.unitarity_error is None:
        raise RuntimeError("Source verification did not return a unitarity residual.")
    if source_verification.block is None:
        raise RuntimeError("Source verification did not return its extracted block.")

    composition_started = perf_counter()
    circuit = diagonal_encoding.circuit.copy_empty_like()
    circuit.global_phase = 0
    circuit.compose(
        fourier, qubits=diagonal_encoding.system_qubits, inplace=True
    )
    circuit.compose(diagonal_encoding.circuit, inplace=True)
    circuit.compose(
        inverse_fourier,
        qubits=diagonal_encoding.system_qubits,
        inplace=True,
    )
    composition_seconds = perf_counter() - composition_started

    construction_seconds = (
        diagonalization.classical_preprocessing_seconds
        + perf_counter()
        - construction_started
    )
    final_verification = verify_block_encoding(
        circuit,
        diagonalization.circulant_matrix,
        diagonal_encoding.alpha,
        system_qubits=diagonal_encoding.system_qubits,
        ancilla_qubits=diagonal_encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    final_error_abs = _block_error(final_verification)
    if (
        final_verification.block is None
        or final_verification.unitarity_error is None
    ):
        raise RuntimeError(
            "Final verification did not return its block and unitarity residual."
        )

    transpiled_started = perf_counter()
    transpiled_circuit = transpile(
        circuit,
        basis_gates=list(transpile_basis_gates),
        optimization_level=transpile_optimization_level,
        seed_transpiler=seed_transpiler,
    )
    transpilation_seconds = perf_counter() - transpiled_started
    transpiled_verification = verify_block_encoding(
        transpiled_circuit,
        diagonalization.circulant_matrix,
        diagonal_encoding.alpha,
        system_qubits=diagonal_encoding.system_qubits,
        ancilla_qubits=diagonal_encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    transpiled_error_abs = _block_error(transpiled_verification)
    if transpiled_verification.unitarity_error is None:
        raise RuntimeError(
            "Transpiled verification did not return a unitarity residual."
        )

    source_block_norm = _spectral_norm(
        source_verification.block, "Source ancilla block"
    )
    expected_composition = (
        expected_fourier.conj().T
        @ source_verification.block
        @ expected_fourier
    )
    alpha = diagonal_encoding.alpha
    composition_error_abs = alpha * _spectral_norm(
        final_verification.block - expected_composition,
        "Measured composition residual",
    )
    alpha_min = diagonalization.spectral_norm_fourier
    source_error_bound_abs = diagonal_encoding.error_bound
    source_error_bound_normalized = (
        source_error_bound_abs / alpha
        if source_error_bound_abs is not None
        else None
    )
    source_error_measured_normalized = source_error_abs / alpha
    final_error_normalized = final_error_abs / alpha
    composition_error_normalized = composition_error_abs / alpha
    transpiled_error_normalized = transpiled_error_abs / alpha
    kappa = alpha_min / alpha

    conditional_bound: ErrorPropagationBound
    if (
        source_error_bound_normalized is not None
        and source_verification.unitarity_error <= verification_tolerance
        and forward_unitarity_error <= verification_tolerance
        and inverse_unitarity_error <= verification_tolerance
    ):
        forward_operator_norm = _spectral_norm(
            forward_unitary, "Synthesized forward Fourier operator"
        )
        value = (
            source_error_bound_normalized * forward_operator_norm
            + inverse_synthesis_error * source_block_norm * forward_operator_norm
            + kappa * forward_synthesis_error
            + diagonalization.reconstruction_error_abs / alpha
        )
        conditional_bound = ErrorPropagationBound(
            value_alpha_normalized=value,
            status="conditional_not_certified",
            assumptions=(
                "D2's source error_bound is a valid bound for its declared diagonal input.",
                "The measured Fourier synthesis residuals and float64 reconstruction "
                "residual are representative of the implemented matrices.",
                "The explicitly constructed mathematical Fourier matrix is unitary.",
                "The source circuit passed its numerical unitarity tolerance.",
                "The measured source-block and forward-Fourier operator norms are "
                "representative of the implemented matrices.",
                "All reported spectral norms are float64 numerical measurements.",
            ),
            unavailable_reason=None,
            measured_error_covered=(
                final_error_normalized
                <= value + verification_tolerance / alpha
            ),
        )
    else:
        conditional_bound = ErrorPropagationBound(
            value_alpha_normalized=None,
            status="unavailable",
            assumptions=(),
            unavailable_reason=(
                "A source error bound is unavailable or a synthesized Fourier "
                "circuit failed its numerical unitarity tolerance."
            ),
            measured_error_covered=None,
        )

    qiskit_version = importlib.metadata.version("qiskit")
    git_commit = _qbed_git_commit()
    first_column_hash = _column_sha256(column)
    resources = CirculantResourceMetrics(
        source_gate_counts=_gate_counts(circuit),
        transpiled_gate_counts=_gate_counts(transpiled_circuit),
        source_depth=circuit.depth(),
        transpiled_depth=transpiled_circuit.depth(),
        source_two_qubit_depth=_two_qubit_depth(circuit),
        transpiled_two_qubit_depth=_two_qubit_depth(transpiled_circuit),
        source_size=circuit.size(),
        transpiled_size=transpiled_circuit.size(),
        classical_preprocessing_seconds=(
            diagonalization.classical_preprocessing_seconds
        ),
        fourier_synthesis_and_check_seconds=fourier_synthesis_seconds,
        d2_construction_seconds=d2_construction_seconds,
        circuit_composition_seconds=composition_seconds,
        construction_seconds=construction_seconds,
        transpilation_seconds=transpilation_seconds,
        basis_gates=transpile_basis_gates,
        optimization_level=transpile_optimization_level,
        seed_transpiler=seed_transpiler,
    )
    parameters: tuple[tuple[str, object], ...] = (
        ("dimension", dimension),
        ("fourier_convention", "F[j,k]=exp(-2*pi*i*j*k/N)/sqrt(N)"),
        ("first_column_sha256", first_column_hash),
        (
            "eigenvalues",
            tuple(
                (float(value.real), float(value.imag))
                for value in diagonalization.eigenvalues
            ),
        ),
        ("alpha_min", alpha_min),
        ("d2_alpha", alpha),
        ("diagonal_mode", diagonal_mode),
        ("diagonal_tolerance", diagonal_tolerance),
        ("rotation_tolerance", rotation_tolerance),
        ("verification_tolerance", verification_tolerance),
        ("max_dense_qubits", max_dense_qubits),
        ("transpile_basis_gates", transpile_basis_gates),
        ("transpile_optimization_level", transpile_optimization_level),
        ("seed_transpiler", seed_transpiler),
        ("qiskit_version", qiskit_version),
        ("qbed_git_commit", git_commit),
        ("source_gate_counts", resources.source_gate_counts),
        ("transpiled_gate_counts", resources.transpiled_gate_counts),
        ("source_depth", resources.source_depth),
        ("transpiled_depth", resources.transpiled_depth),
        ("source_size", resources.source_size),
        ("transpiled_size", resources.transpiled_size),
        ("classical_preprocessing_seconds", resources.classical_preprocessing_seconds),
        (
            "fourier_synthesis_and_check_seconds",
            resources.fourier_synthesis_and_check_seconds,
        ),
        ("d2_construction_seconds", resources.d2_construction_seconds),
        ("circuit_composition_seconds", resources.circuit_composition_seconds),
        ("construction_seconds", resources.construction_seconds),
        ("transpilation_seconds", resources.transpilation_seconds),
    )
    encoding = BlockEncoding(
        circuit=circuit,
        alpha=alpha,
        system_qubits=diagonal_encoding.system_qubits,
        ancilla_qubits=diagonal_encoding.ancilla_qubits,
        method_id="circulant_fourier",
        variant=(
            ""
            if diagonal_mode == "exact"
            and diagonal_tolerance == 0.0
            and rotation_tolerance == 0.0
            else (
                f"mode={diagonal_mode},tolerance={diagonal_tolerance:g},"
                f"rotation_tolerance={rotation_tolerance:g}"
            )
        ),
        input_shape=(dimension, dimension),
        exact=False,
        error_bound=None,
        parameters=parameters,
        warnings=(
            "Numerical Fourier, diagonalization, and block checks do not prove "
            "exact equality; no certified E8.3 output error bound is claimed.",
        ),
        construction_seconds=construction_seconds,
        implementation_version="QBED E8.3",
        prior_art=(
            "Circulant diagonalization by the discrete Fourier transform; "
            "diagonal encoding synthesized by QBED D2."
        ),
    )
    diagnostics = CirculantDiagnostics(
        dimension=dimension,
        alpha_min=alpha_min,
        alpha=alpha,
        first_column_sha256=first_column_hash,
        fourier_forward_unitarity_error=forward_unitarity_error,
        fourier_inverse_unitarity_error=inverse_unitarity_error,
        source_unitarity_error=source_verification.unitarity_error,
        final_unitarity_error=final_verification.unitarity_error,
        transpiled_unitarity_error=transpiled_verification.unitarity_error,
        fourier_forward_synthesis_error_abs=forward_synthesis_error,
        fourier_inverse_synthesis_error_abs=inverse_synthesis_error,
        diagonalization_error_abs=diagonalization.diagonalization_error_abs,
        diagonalization_reconstruction_error_abs=(
            diagonalization.reconstruction_error_abs
        ),
        source_encoding_error_abs=source_error_abs,
        source_encoding_error_alpha_normalized=source_error_measured_normalized,
        source_error_bound_abs=source_error_bound_abs,
        source_error_bound_alpha_normalized=source_error_bound_normalized,
        source_block_norm=source_block_norm,
        final_block_error_abs=final_error_abs,
        final_block_error_alpha_normalized=final_error_normalized,
        composition_error_abs=composition_error_abs,
        composition_error_alpha_normalized=composition_error_normalized,
        transpiled_block_error_abs=transpiled_error_abs,
        transpiled_block_error_alpha_normalized=transpiled_error_normalized,
        conditional_error_bound=conditional_bound,
        global_phase_ignored=False,
    )
    status: _RESULT_STATUS = (
        "verified_within_tolerance"
        if (
            source_verification.status == "verified_within_tolerance"
            and final_verification.status == "verified_within_tolerance"
            and transpiled_verification.status == "verified_within_tolerance"
            and forward_unitarity_error <= verification_tolerance
            and inverse_unitarity_error <= verification_tolerance
            and forward_synthesis_error <= verification_tolerance
            and inverse_synthesis_error <= verification_tolerance
            and diagonalization.diagonalization_error_abs
            <= verification_tolerance
            and diagonalization.reconstruction_error_abs
            <= verification_tolerance
            and composition_error_abs <= verification_tolerance
        )
        else "failed"
    )
    return CirculantBlockEncodingResult(
        encoding=encoding,
        diagonal_encoding=diagonal_encoding,
        diagonalization=diagonalization,
        fourier_circuit=fourier,
        inverse_fourier_circuit=inverse_fourier,
        transpiled_circuit=transpiled_circuit,
        source_verification=source_verification,
        final_verification=final_verification,
        transpiled_verification=transpiled_verification,
        diagnostics=diagnostics,
        resources=resources,
        status=status,
    )


def build_circulant_block_encoding(
    matrix: ArrayLike,
    *,
    diagonal_mode: Literal["exact", "approximate"] = "exact",
    diagonal_tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = _MAX_DENSE_VERIFICATION_QUBITS,
    transpile_basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx"),
    transpile_optimization_level: int = 0,
    seed_transpiler: int = 0,
) -> CirculantBlockEncodingResult:
    """Build and independently verify an encoding of an exactly circulant matrix.

    The input must have power-of-two size and satisfy the circulant indexing
    convention exactly. An approximate structural match is rejected rather
    than projected. The circuit applies ``F``, D2's encoding of
    ``diag(fft(c))``, then ``F†`` to the system register. D2's normalization
    ``alpha`` and register partition are preserved.

    The conditional normalized estimate is
    ``epsilon_D*||S|| + delta_Fdagger*||B||*||S|| + kappa*delta_F + rho``,
    where ``epsilon_D = D2.error_bound / alpha``, ``S`` is the synthesized
    forward transform, ``delta_Fdagger = ||S† - F†||_2``, ``delta_F =
    ||S - F||_2``, ``B`` is D2's extracted block,
    ``kappa = max(abs(fft(c))) / alpha``, and
    ``rho = ||F† diag(fft(c)) F - C||_2 / alpha``. This formula uses measured
    float64 residuals and is not a certified error bound.
    """
    values = _validated_matrix(matrix, "matrix")
    _validate_power_of_two_dimension(int(values.shape[0]))
    max_dense_qubits = _validate_dense_limit(max_dense_qubits)
    required_qubits = (int(values.shape[0]) - 1).bit_length() + 1
    if required_qubits > max_dense_qubits:
        raise ValueError(
            f"E8.3 dense verification needs {required_qubits} qubits; "
            f"the configured limit is {max_dense_qubits}."
        )
    validation = validate_circulant_matrix(values)
    if not validation.exact_circulant:
        raise ValueError(
            "matrix must be exactly circulant; approximate structure is not "
            "silently projected."
        )
    return build_circulant_block_encoding_from_column(
        np.asarray(validation.first_column, dtype=np.complex128),
        diagonal_mode=diagonal_mode,
        diagonal_tolerance=diagonal_tolerance,
        rotation_tolerance=rotation_tolerance,
        verification_tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
        transpile_basis_gates=transpile_basis_gates,
        transpile_optimization_level=transpile_optimization_level,
        seed_transpiler=seed_transpiler,
    )


def build_circulant_block_encoding_from_column(
    first_column: ArrayLike,
    *,
    diagonal_mode: Literal["exact", "approximate"] = "exact",
    diagonal_tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = _MAX_DENSE_VERIFICATION_QUBITS,
    transpile_basis_gates: tuple[str, ...] = ("rz", "sx", "x", "cx"),
    transpile_optimization_level: int = 0,
    seed_transpiler: int = 0,
) -> CirculantBlockEncodingResult:
    """Build a circulant encoding from its first column ``c``."""
    column = _validated_column(first_column)
    _validate_power_of_two_dimension(int(column.size))
    if diagonal_mode not in ("exact", "approximate"):
        raise ValueError("diagonal_mode must be 'exact' or 'approximate'.")
    diagonal_tolerance = _validate_tolerance(
        "diagonal_tolerance", diagonal_tolerance
    )
    rotation_tolerance = _validate_tolerance(
        "rotation_tolerance", rotation_tolerance
    )
    verification_tolerance = _validate_tolerance(
        "verification_tolerance", verification_tolerance
    )
    if diagonal_mode == "exact" and (
        diagonal_tolerance != 0.0 or rotation_tolerance != 0.0
    ):
        raise ValueError("Exact diagonal_mode requires both tolerances to be zero.")
    max_dense_qubits = _validate_dense_limit(max_dense_qubits)
    required_qubits = (int(column.size) - 1).bit_length() + 1
    if required_qubits > max_dense_qubits:
        raise ValueError(
            f"E8.3 dense verification needs {required_qubits} qubits; "
            f"the configured limit is {max_dense_qubits}."
        )
    if (
        not isinstance(transpile_optimization_level, (int, np.integer))
        or isinstance(transpile_optimization_level, (bool, np.bool_))
        or transpile_optimization_level not in (0, 1, 2, 3)
    ):
        raise ValueError("transpile_optimization_level must be in [0, 3].")
    if (
        not isinstance(seed_transpiler, (int, np.integer))
        or isinstance(seed_transpiler, (bool, np.bool_))
        or seed_transpiler < 0
    ):
        raise ValueError("seed_transpiler must be a non-negative integer.")
    if (
        not isinstance(transpile_basis_gates, tuple)
        or not transpile_basis_gates
        or any(not isinstance(gate, str) or not gate for gate in transpile_basis_gates)
        or len(set(transpile_basis_gates)) != len(transpile_basis_gates)
    ):
        raise ValueError(
            "transpile_basis_gates must be a non-empty tuple of unique gate names."
        )
    diagonalization = diagonalize_circulant(_circulant_from_column(column))
    return _make_encoding(
        column,
        diagonalization,
        diagonal_mode=diagonal_mode,
        diagonal_tolerance=diagonal_tolerance,
        rotation_tolerance=rotation_tolerance,
        verification_tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
        transpile_basis_gates=transpile_basis_gates,
        transpile_optimization_level=int(transpile_optimization_level),
        seed_transpiler=int(seed_transpiler),
    )


__all__ = [
    "CirculantBlockEncodingResult",
    "CirculantDiagonalization",
    "CirculantDiagnostics",
    "CirculantResourceMetrics",
    "CirculantValidation",
    "build_circulant_block_encoding",
    "build_circulant_block_encoding_from_column",
    "build_fourier_circuit",
    "circulant_eigenvalues",
    "diagonalize_circulant",
    "fourier_matrix",
    "validate_circulant_matrix",
]
