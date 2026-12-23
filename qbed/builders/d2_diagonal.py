"""D2 block encodings for real and complex diagonal matrices."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal, Sequence, overload

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.circuit import Qubit


@dataclass(frozen=True)
class OmittedRotation:
    """A multiplexed rotation omitted by approximate synthesis."""

    family: Literal["ry", "rz"]
    walsh_index: int
    angle: float
    operator_distance_bound: float


@dataclass(frozen=True)
class ApproximationReport:
    """Explicit bounds and diagnostics for one D2 construction."""

    mode: Literal["exact", "approximate"]
    tolerance: float
    rotation_tolerance: float
    truncated_entries: tuple[tuple[int, int], ...]
    input_error_frobenius_bound: float
    input_error_spectral_upper_bound: float
    omitted_rotations: tuple[OmittedRotation, ...]
    rotation_operator_error_bound: float
    numerical_warnings: tuple[str, ...]
    classical_preprocessing_seconds: float
    circuit_synthesis_seconds: float


def _fwht(values: np.ndarray) -> np.ndarray:
    """Return the unnormalized Walsh-Hadamard transform of a vector."""
    transformed = np.array(values, dtype=np.float64, copy=True)
    if transformed.ndim != 1 or transformed.size == 0:
        raise ValueError("FWHT input must be a non-empty vector.")
    if transformed.size & (transformed.size - 1):
        raise ValueError("FWHT input length must be a power of two.")

    width = 1
    while width < transformed.size:
        blocks = transformed.reshape(-1, 2 * width)
        left = blocks[:, :width].copy()
        right = blocks[:, width:].copy()
        blocks[:, :width] = left + right
        blocks[:, width:] = left - right
        width *= 2
    return transformed


def _rotation_distance_bound(angle: float) -> float:
    """Compute ||R(angle) - I||_2 for an RY or RZ rotation."""
    return 2.0 * abs(math.sin(angle / 4.0))


def _append_multiplexed_rotation(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    target: Qubit,
    coefficients: np.ndarray,
    family: Literal["ry", "rz"],
    rotation_tolerance: float,
    omitted: list[OmittedRotation],
) -> None:
    gray_code = [index ^ (index >> 1) for index in range(coefficients.size)]
    append_rotation = circuit.ry if family == "ry" else circuit.rz

    for position, walsh_index in enumerate(gray_code):
        angle = float(coefficients[walsh_index])
        omit = (
            rotation_tolerance > 0.0
            and angle != 0.0
            and abs(angle) <= rotation_tolerance
        )
        if omit:
            omitted.append(
                OmittedRotation(
                    family=family,
                    walsh_index=walsh_index,
                    angle=angle,
                    operator_distance_bound=_rotation_distance_bound(angle),
                )
            )
        elif angle != 0.0:
            append_rotation(angle, target)

        next_position = (position + 1) % len(gray_code)
        changed_mask = walsh_index ^ gray_code[next_position]
        if changed_mask:
            control_bit = changed_mask.bit_length() - 1
            circuit.cx(controls[control_bit], target)


def _stable_complex_magnitudes(values: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        return np.hypot(values.real, values.imag)


def _scaled_frobenius_norm(values: np.ndarray) -> float:
    magnitudes = _stable_complex_magnitudes(values)
    maximum = float(np.max(magnitudes)) if magnitudes.size else 0.0
    if maximum == 0.0:
        return 0.0
    return maximum * float(np.sqrt(np.sum((magnitudes / maximum) ** 2)))


@overload
def build_diagonal_block_encoding(
    matrix: ArrayLike,
    *,
    mode: Literal["exact"] | Literal["approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    return_report: Literal[False] = False,
) -> tuple[QuantumCircuit, float]: ...


@overload
def build_diagonal_block_encoding(
    matrix: ArrayLike,
    *,
    mode: Literal["exact"] | Literal["approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    return_report: Literal[True],
) -> tuple[QuantumCircuit, float, ApproximationReport]: ...


def build_diagonal_block_encoding(
    matrix: ArrayLike,
    *,
    mode: Literal["exact", "approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    return_report: bool = False,
) -> tuple[QuantumCircuit, float] | tuple[
    QuantumCircuit, float, ApproximationReport
]:
    """Build a one-ancilla block encoding of a diagonal matrix.

    Exact mode rejects all nonzero off-diagonal entries and nonzero
    tolerances. Approximate mode may truncate entries whose complex modulus
    is at most ``tolerance`` and Walsh-synthesis rotations whose absolute
    angle is at most ``rotation_tolerance`` (in radians). The circuit is
    padded to the next power-of-two system dimension.

    The returned ``alpha`` is the maximum modulus of the retained diagonal
    entries, or 1 for the zero matrix. With ``return_report=True``, explicit
    truncation bounds and float64 diagnostics are also returned.
    """
    build_started = perf_counter()
    if mode not in ("exact", "approximate"):
        raise ValueError("mode must be 'exact' or 'approximate'.")
    for name, value in (
        ("tolerance", tolerance),
        ("rotation_tolerance", rotation_tolerance),
    ):
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"{name} must be finite and non-negative.")
        if mode == "exact" and value != 0.0:
            raise ValueError(f"{name} must be zero in exact mode.")

    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1]:
        raise ValueError("The matrix must be square.")
    if raw.shape[0] == 0:
        raise ValueError("The matrix must not be empty.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("The matrix must contain real or complex numeric values.")

    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("The matrix contains non-finite or out-of-range values.")

    warnings: list[str] = []
    if not np.array_equal(raw, values):
        warnings.append(
            "Input values changed during conversion to complex128/float64."
        )

    magnitudes = _stable_complex_magnitudes(values)
    if not np.all(np.isfinite(magnitudes)):
        raise OverflowError("A complex coefficient modulus exceeds float64 range.")

    off_diagonal = values.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    off_diagonal_magnitudes = _stable_complex_magnitudes(off_diagonal)
    if mode == "exact" and np.any(off_diagonal != 0.0):
        raise ValueError("The matrix must be exactly diagonal in exact mode.")
    if mode == "approximate" and np.any(
        off_diagonal_magnitudes > tolerance
    ):
        raise ValueError(
            "Off-diagonal entries larger than tolerance are unsupported by D2."
        )

    truncated_mask = (magnitudes != 0.0) & (magnitudes <= tolerance)
    if mode == "exact":
        truncated_mask.fill(False)
    truncated_indices = tuple(
        (int(row), int(column))
        for row, column in np.argwhere(truncated_mask)
    )
    truncated_values = np.where(truncated_mask, values, 0.0)
    approximation_bound = _scaled_frobenius_norm(truncated_values)
    if not math.isfinite(approximation_bound):
        raise OverflowError("The approximation error bound exceeds float64 range.")
    retained = values.copy()
    retained[truncated_mask] = 0.0

    diagonal = np.diag(retained)
    diagonal_magnitudes = _stable_complex_magnitudes(diagonal)
    alpha = float(np.max(diagonal_magnitudes))
    if alpha == 0.0:
        alpha = 1.0

    dimension = values.shape[0]
    system_qubits = (dimension - 1).bit_length()
    padded_dimension = 1 << system_qubits
    padded_diagonal = np.zeros(padded_dimension, dtype=np.complex128)
    padded_diagonal[:dimension] = diagonal
    nonzero_before_normalization = padded_diagonal != 0.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        ratios = padded_diagonal / alpha
    normalization_underflow = nonzero_before_normalization & (ratios == 0.0)
    for index in np.flatnonzero(normalization_underflow):
        warnings.append(
            f"Nonzero diagonal coefficient {index} underflowed to zero during "
            "normalization by alpha."
        )
    ratio_magnitudes = _stable_complex_magnitudes(ratios)
    if np.any(~np.isfinite(ratio_magnitudes)):
        raise FloatingPointError("A normalized diagonal coefficient is not finite.")
    if np.any(ratio_magnitudes > 1.0):
        warnings.append(
            "A normalized coefficient exceeded unit modulus from rounding; "
            "its modulus was clamped for rotation synthesis."
        )
    ratio_magnitudes = np.clip(ratio_magnitudes, 0.0, 1.0)

    transverse = np.sqrt(np.maximum(0.0, (1.0 - ratio_magnitudes) * (1.0 + ratio_magnitudes)))
    ry_angles = 2.0 * np.arctan2(transverse, ratio_magnitudes)
    phases = np.angle(ratios)
    phases[ratio_magnitudes == 0.0] = 0.0
    rz_angles = -2.0 * phases

    reconstructed = np.exp(1j * phases) * np.cos(ry_angles / 2.0)
    for index, ratio in enumerate(ratios):
        error = abs(complex(reconstructed[index]) - complex(ratio))
        if ratio != 0.0 and reconstructed[index] == 0.0:
            warnings.append(
                f"Normalized diagonal coefficient {index} underflowed during "
                "rotation reconstruction."
            )
        elif ratio != 0.0 and error > 8.0 * np.finfo(np.float64).eps * abs(ratio):
            warnings.append(
                f"Normalized diagonal coefficient {index} has relative "
                f"rotation-reconstruction error {error / abs(ratio):.6g}."
            )

    ry_coefficients = _fwht(ry_angles) / padded_dimension
    rz_coefficients = _fwht(rz_angles) / padded_dimension
    classical_preprocessing_seconds = perf_counter() - build_started

    system = QuantumRegister(system_qubits, "system")
    ancilla = QuantumRegister(1, "ancilla")
    circuit = QuantumCircuit(system, ancilla)
    omitted: list[OmittedRotation] = []
    synthesis_started = perf_counter()
    if np.any(diagonal != 0.0):
        _append_multiplexed_rotation(
            circuit,
            tuple(system),
            ancilla[0],
            ry_coefficients,
            "ry",
            rotation_tolerance,
            omitted,
        )
        _append_multiplexed_rotation(
            circuit,
            tuple(system),
            ancilla[0],
            rz_coefficients,
            "rz",
            rotation_tolerance,
            omitted,
        )
    else:
        circuit.x(ancilla[0])
    circuit_synthesis_seconds = perf_counter() - synthesis_started

    report = ApproximationReport(
        mode=mode,
        tolerance=float(tolerance),
        rotation_tolerance=float(rotation_tolerance),
        truncated_entries=truncated_indices,
        input_error_frobenius_bound=approximation_bound,
        input_error_spectral_upper_bound=approximation_bound,
        omitted_rotations=tuple(omitted),
        rotation_operator_error_bound=sum(
            rotation.operator_distance_bound for rotation in omitted
        ),
        numerical_warnings=tuple(dict.fromkeys(warnings)),
        classical_preprocessing_seconds=classical_preprocessing_seconds,
        circuit_synthesis_seconds=circuit_synthesis_seconds,
    )
    if return_report:
        return circuit, alpha, report
    return circuit, alpha
