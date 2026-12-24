"""D2 block encodings for real and complex diagonal matrices."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal, overload

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, QuantumRegister
from qbed.builders._multiplexer import (
    OmittedRotation,
    append_multiplexed_rotation as _append_multiplexed_rotation,
    fwht as _fwht,
)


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
    encoding: Literal["ry_rz", "signed_ry"] = "ry_rz"
    cx_pruning: bool = False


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
    encoding: Literal["ry_rz", "signed_ry", "auto"] = "ry_rz",
    cx_pruning: bool = False,
    return_report: Literal[False] = False,
) -> tuple[QuantumCircuit, float]: ...


@overload
def build_diagonal_block_encoding(
    matrix: ArrayLike,
    *,
    mode: Literal["exact"] | Literal["approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    encoding: Literal["ry_rz", "signed_ry", "auto"] = "ry_rz",
    cx_pruning: bool = False,
    return_report: Literal[True],
) -> tuple[QuantumCircuit, float, ApproximationReport]: ...


def build_diagonal_block_encoding(
    matrix: ArrayLike,
    *,
    mode: Literal["exact", "approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    encoding: Literal["ry_rz", "signed_ry", "auto"] = "ry_rz",
    cx_pruning: bool = False,
    return_report: bool = False,
) -> tuple[QuantumCircuit, float] | tuple[
    QuantumCircuit, float, ApproximationReport
]:
    """Build a one-ancilla block encoding of a diagonal matrix.

    Exact mode rejects all nonzero off-diagonal entries and nonzero
    tolerances. Approximate mode may truncate entries whose complex modulus
    is at most ``tolerance`` and Walsh-synthesis rotations whose absolute
    angle is at most ``rotation_tolerance`` (in radians). ``encoding`` selects
    the complex RY/RZ construction, a real signed-RY construction, or automatic
    selection. ``cx_pruning`` combines cancelling CX gates by parity; it is an
    exact circuit identity. The circuit is padded to a power-of-two dimension.

    The returned ``alpha`` is the maximum modulus of the retained diagonal
    entries, or 1 for the zero matrix. With ``return_report=True``, explicit
    truncation bounds and float64 diagnostics are also returned.
    """
    build_started = perf_counter()
    if mode not in ("exact", "approximate"):
        raise ValueError("mode must be 'exact' or 'approximate'.")
    if encoding not in ("ry_rz", "signed_ry", "auto"):
        raise ValueError("encoding must be 'ry_rz', 'signed_ry', or 'auto'.")
    if not isinstance(cx_pruning, (bool, np.bool_)):
        raise TypeError("cx_pruning must be a boolean.")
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

    real_diagonal = bool(np.all(ratios.imag == 0.0))
    if encoding == "signed_ry" and not real_diagonal:
        raise ValueError("encoding='signed_ry' requires a real retained diagonal.")
    use_signed_ry = encoding == "signed_ry" or (
        encoding == "auto" and real_diagonal
    )
    if use_signed_ry:
        signed = np.clip(ratios.real, -1.0, 1.0)
        transverse = np.sqrt(np.maximum(0.0, (1.0 - signed) * (1.0 + signed)))
        ry_angles = 2.0 * np.arctan2(transverse, signed)
        phases = np.zeros(padded_dimension, dtype=np.float64)
    else:
        transverse = np.sqrt(
            np.maximum(0.0, (1.0 - ratio_magnitudes) * (1.0 + ratio_magnitudes))
        )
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
            cx_pruning=bool(cx_pruning),
        )
        if not use_signed_ry:
            _append_multiplexed_rotation(
                circuit,
                tuple(system),
                ancilla[0],
                rz_coefficients,
                "rz",
                rotation_tolerance,
                omitted,
                cx_pruning=bool(cx_pruning),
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
        encoding="signed_ry" if use_signed_ry else "ry_rz",
        cx_pruning=bool(cx_pruning),
    )
    if return_report:
        return circuit, alpha, report
    return circuit, alpha
