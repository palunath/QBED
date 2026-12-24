"""Independent numerical verification for block-encoding circuits."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Protocol, Sequence

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator


VerificationStatus = Literal[
    "verified_within_tolerance", "failed", "impossible"
]


@dataclass(frozen=True)
class VerificationReport:
    """Numerical results for one block-encoding verification."""

    status: VerificationStatus
    unitarity_error: float | None
    block_error: float | None
    relative_error: float | None
    tolerance: float
    alpha: float
    block: np.ndarray | None
    reconstructed_matrix: np.ndarray | None
    difference_matrix: np.ndarray | None
    theoretical_error_bound: float | None
    theoretical_bound_covers_error: bool | None
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class ControlledVerificationReport:
    """Numerical comparison of a controlled circuit with controlled U."""

    status: VerificationStatus
    operator_error: float | None
    unitarity_error: float | None
    tolerance: float
    warnings: tuple[str, ...]


class ApproximationBounds(Protocol):
    input_error_spectral_upper_bound: float
    rotation_operator_error_bound: float


def _circuit_unitary(circuit: QuantumCircuit) -> np.ndarray:
    """Return the circuit unitary in its input (logical) qubit ordering.

    Qiskit transpilation can record initial and final qubit permutations in
    ``circuit.layout`` instead of emitting SWAP gates. ``Operator.from_circuit``
    applies that layout once; do not apply ``final_layout`` separately.
    """
    if getattr(circuit, "layout", None) is not None:
        return Operator.from_circuit(circuit).data
    return Operator(circuit).data


def _validate_qubit_partition(
    total_qubits: int,
    system_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
) -> None:
    system = tuple(system_qubits)
    ancilla = tuple(ancilla_qubits)
    if not ancilla:
        raise ValueError("At least one ancilla qubit is required.")
    if len(set(system)) != len(system) or len(set(ancilla)) != len(ancilla):
        raise ValueError("Qubit indices must not be repeated.")
    if set(system).intersection(ancilla):
        raise ValueError("System and ancilla qubits must be disjoint.")
    if set(system).union(ancilla) != set(range(total_qubits)):
        raise ValueError("System and ancilla indices must partition all qubits.")
    if any(index < 0 or index >= total_qubits for index in (*system, *ancilla)):
        raise ValueError("A qubit index is outside the circuit.")


def extract_ancilla_block(
    unitary: ArrayLike,
    *,
    system_qubits: Sequence[int],
    ancilla_qubits: Sequence[int],
    ancilla_state: int = 0,
) -> np.ndarray:
    """Extract ``<ancilla_state|U|ancilla_state>`` in logical system order.

    Qubit indices use Qiskit's little-endian matrix convention. The order of
    ``system_qubits`` defines the logical low-to-high system-bit order; no
    assumption is made that ancillas are the final circuit qubits.
    """
    matrix = np.asarray(unitary, dtype=np.complex128)
    if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        raise ValueError("The unitary matrix must be square.")
    dimension = matrix.shape[0]
    if dimension == 0 or dimension & (dimension - 1):
        raise ValueError("The unitary dimension must be a power of two.")
    total_qubits = dimension.bit_length() - 1
    _validate_qubit_partition(total_qubits, system_qubits, ancilla_qubits)
    ancilla_dimension = 1 << len(ancilla_qubits)
    if not isinstance(ancilla_state, int) or not 0 <= ancilla_state < ancilla_dimension:
        raise ValueError("ancilla_state is outside the ancilla register.")

    system_dimension = 1 << len(system_qubits)
    indices = []
    for system_index in range(system_dimension):
        physical_index = 0
        for logical_bit, physical_qubit in enumerate(system_qubits):
            physical_index |= ((system_index >> logical_bit) & 1) << physical_qubit
        for logical_bit, physical_qubit in enumerate(ancilla_qubits):
            physical_index |= ((ancilla_state >> logical_bit) & 1) << physical_qubit
        indices.append(physical_index)
    return matrix[np.ix_(indices, indices)]


def block_error_bound(
    alpha: float, approximation_report: ApproximationBounds
) -> float:
    """Combine source-truncation and omitted-rotation bounds without overlap."""
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    input_bound = float(approximation_report.input_error_spectral_upper_bound)
    rotation_bound = float(approximation_report.rotation_operator_error_bound)
    if not math.isfinite(input_bound) or input_bound < 0.0:
        raise ValueError("The input approximation bound must be finite and non-negative.")
    if not math.isfinite(rotation_bound) or rotation_bound < 0.0:
        raise ValueError("The rotation approximation bound must be finite and non-negative.")
    return input_bound + alpha * rotation_bound


def _infer_register_partition(
    circuit: QuantumCircuit,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    system_qubits: list[int] = []
    ancilla_qubits: list[int] = []
    for register in circuit.qregs:
        indices = [circuit.find_bit(qubit).index for qubit in register]
        if register.name == "ancilla":
            ancilla_qubits.extend(indices)
        else:
            system_qubits.extend(indices)
    if not ancilla_qubits:
        raise ValueError(
            "Provide system_qubits and ancilla_qubits for circuits without "
            "an 'ancilla' register."
        )
    return tuple(system_qubits), tuple(ancilla_qubits)


def verify_block_encoding(
    circuit: QuantumCircuit,
    matrix: ArrayLike,
    alpha: float,
    *,
    system_qubits: Sequence[int] | None = None,
    ancilla_qubits: Sequence[int] | None = None,
    tolerance: float = 1e-10,
    theoretical_error_bound: float | None = None,
    max_dense_qubits: int = 9,
) -> VerificationReport:
    """Independently measure unitarity and the requested ancilla-zero block.

    Dense simulation is refused above ``max_dense_qubits``. A successful
    report means numerical agreement within ``tolerance`` only; it is not a
    proof of an exact mathematical identity.
    """
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative.")
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    if max_dense_qubits < 1:
        raise ValueError("max_dense_qubits must be positive.")
    source = np.asarray(matrix)
    if source.ndim != 2 or source.shape[0] != source.shape[1] or source.shape[0] == 0:
        raise ValueError("The input matrix must be non-empty and square.")
    if source.dtype.kind not in "iufc":
        raise TypeError("The input matrix must be numeric.")
    target = np.asarray(source, dtype=np.complex128)
    if not np.all(np.isfinite(target)):
        raise ValueError("The input matrix must contain finite values.")
    if system_qubits is None and ancilla_qubits is None:
        system_qubits, ancilla_qubits = _infer_register_partition(circuit)
    elif system_qubits is None or ancilla_qubits is None:
        raise ValueError("Specify both system_qubits and ancilla_qubits.")
    _validate_qubit_partition(
        circuit.num_qubits, system_qubits, ancilla_qubits
    )
    system_dimension = 1 << len(system_qubits)
    if target.shape[0] > system_dimension:
        raise ValueError("The input matrix does not fit in the system subspace.")
    if theoretical_error_bound is not None and (
        not math.isfinite(theoretical_error_bound) or theoretical_error_bound < 0.0
    ):
        raise ValueError("theoretical_error_bound must be finite and non-negative.")

    if circuit.num_qubits > max_dense_qubits:
        return VerificationReport(
            status="impossible",
            unitarity_error=None,
            block_error=None,
            relative_error=None,
            tolerance=tolerance,
            alpha=float(alpha),
            block=None,
            reconstructed_matrix=None,
            difference_matrix=None,
            theoretical_error_bound=theoretical_error_bound,
            theoretical_bound_covers_error=None,
            warnings=(
                f"Dense verification is limited to {max_dense_qubits} qubits; "
                f"the circuit has {circuit.num_qubits}.",
            ),
        )

    unitary = _circuit_unitary(circuit)
    identity = np.eye(unitary.shape[0], dtype=np.complex128)
    unitarity_error = float(np.linalg.norm(unitary.conj().T @ unitary - identity, ord=2))
    block = extract_ancilla_block(
        unitary,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        ancilla_state=0,
    )
    expected = np.zeros((system_dimension, system_dimension), dtype=np.complex128)
    expected[: target.shape[0], : target.shape[1]] = target
    reconstructed = alpha * block
    difference = expected - reconstructed
    block_error = float(np.linalg.norm(difference, ord=2))
    target_norm = float(np.linalg.norm(expected, ord=2))
    relative_error = block_error / target_norm if target_norm > 0.0 else None
    bound_covers_error = (
        block_error <= theoretical_error_bound + tolerance
        if theoretical_error_bound is not None
        else None
    )

    warnings: list[str] = []
    if unitarity_error > tolerance:
        warnings.append("Circuit unitarity error exceeds the requested tolerance.")
    if block_error > tolerance:
        warnings.append("Measured block-encoding error exceeds the requested tolerance.")
    if bound_covers_error is False:
        warnings.append("Measured error exceeds the supplied theoretical bound.")
    status: VerificationStatus = (
        "verified_within_tolerance"
        if unitarity_error <= tolerance
        and block_error <= tolerance
        and bound_covers_error is not False
        else "failed"
    )
    warnings.append(
        "Numerical tolerance verification is not a proof of exact mathematical equality."
    )
    return VerificationReport(
        status=status,
        unitarity_error=unitarity_error,
        block_error=block_error,
        relative_error=relative_error,
        tolerance=tolerance,
        alpha=float(alpha),
        block=block,
        reconstructed_matrix=reconstructed,
        difference_matrix=difference,
        theoretical_error_bound=theoretical_error_bound,
        theoretical_bound_covers_error=bound_covers_error,
        warnings=tuple(warnings),
    )


def verify_controlled_circuit(
    circuit: QuantumCircuit,
    controlled_circuit: QuantumCircuit,
    *,
    control_qubit: int,
    target_qubits: Sequence[int] | None = None,
    tolerance: float = 1e-10,
    max_dense_qubits: int = 9,
) -> ControlledVerificationReport:
    """Compare a controlled circuit with controlled-U using explicit ordering."""
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("tolerance must be finite and non-negative.")
    if controlled_circuit.num_qubits > max_dense_qubits:
        return ControlledVerificationReport(
            status="impossible",
            operator_error=None,
            unitarity_error=None,
            tolerance=tolerance,
            warnings=(
                f"Dense controlled-circuit verification is limited to "
                f"{max_dense_qubits} qubits.",
            ),
        )
    if controlled_circuit.num_qubits != circuit.num_qubits + 1:
        raise ValueError("The controlled circuit must add exactly one control qubit.")
    if control_qubit < 0 or control_qubit >= controlled_circuit.num_qubits:
        raise ValueError("control_qubit is outside the controlled circuit.")
    if target_qubits is None:
        target_qubits = tuple(
            index
            for index in range(controlled_circuit.num_qubits)
            if index != control_qubit
        )
    if len(target_qubits) != circuit.num_qubits:
        raise ValueError("target_qubits must map every original circuit qubit.")
    if set(target_qubits).intersection((control_qubit,)) or set(target_qubits) | {
        control_qubit
    } != set(range(controlled_circuit.num_qubits)):
        raise ValueError("Control and target qubits must partition the controlled circuit.")

    original = _circuit_unitary(circuit)
    actual = _circuit_unitary(controlled_circuit)
    expected = np.zeros_like(actual)

    def physical_index(target_index: int, control_value: int) -> int:
        index = control_value << control_qubit
        for logical_bit, physical_qubit in enumerate(target_qubits):
            index |= ((target_index >> logical_bit) & 1) << physical_qubit
        return index

    target_dimension = 1 << circuit.num_qubits
    for row in range(target_dimension):
        expected[physical_index(row, 0), physical_index(row, 0)] = 1.0
        for column in range(target_dimension):
            expected[physical_index(row, 1), physical_index(column, 1)] = original[
                row, column
            ]
    operator_error = float(np.linalg.norm(actual - expected, ord=2))
    unitarity_error = float(
        np.linalg.norm(actual.conj().T @ actual - np.eye(actual.shape[0]), ord=2)
    )
    warnings = (
        "Controlled-circuit comparison is numerical and does not prove a "
        "general symbolic identity.",
    )
    status: VerificationStatus = (
        "verified_within_tolerance"
        if operator_error <= tolerance and unitarity_error <= tolerance
        else "failed"
    )
    if status == "failed":
        warnings = (
            "Controlled-circuit operator or unitarity error exceeds tolerance.",
            *warnings,
        )
    return ControlledVerificationReport(
        status=status,
        operator_error=operator_error,
        unitarity_error=unitarity_error,
        tolerance=tolerance,
        warnings=warnings,
    )


__all__ = [
    "ControlledVerificationReport",
    "VerificationReport",
    "block_error_bound",
    "extract_ancilla_block",
    "verify_block_encoding",
    "verify_controlled_circuit",
]