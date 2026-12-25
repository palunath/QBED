"""Local LCU construction and independent verification for matrix addition."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.metadata
import math
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile
from qiskit.circuit.exceptions import CircuitError

from qbed.benchmarker import BenchmarkConfig
from qbed.core import BlockEncoding
from qbed.desktop.build_service import (
    DesktopBuildResult,
    DesktopCircuitMetrics,
    available_methods,
    build_block_encoding,
)
from qbed.verifier import VerificationReport, verify_block_encoding


@dataclass(frozen=True)
class QuantumAdditionResult:
    """Three independently checked encodings and the LCU component circuits."""

    matrix_a: np.ndarray
    matrix_b: np.ndarray
    matrix_sum: np.ndarray
    encoding_a: DesktopBuildResult
    encoding_b: DesktopBuildResult
    circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit
    preparation_circuit: QuantumCircuit
    select_circuit: QuantumCircuit
    unpreparation_circuit: QuantumCircuit
    alpha_theoretical: float
    system_qubits: tuple[int, ...]
    ancilla_qubits: tuple[int, ...]
    source_verification: VerificationReport
    transpiled_verification: VerificationReport
    source_metrics: DesktopCircuitMetrics
    transpiled_metrics: DesktopCircuitMetrics
    benchmark_config: BenchmarkConfig
    status: Literal["verified_within_tolerance", "failed", "impossible"]
    exact: bool
    error_bound_abs: float | None
    warnings: tuple[str, ...]


def _validated_matrix(matrix: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain real or complex values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite complex128 values.")
    return values


def _select_source_builder(
    matrix: np.ndarray, *, max_dense_qubits: int
) -> str:
    choices = {
        choice.method_id: choice
        for choice in available_methods(matrix, max_dense_qubits=max_dense_qubits)
    }
    for method_id in ("d2_diagonal", "svd_dilation"):
        choice = choices.get(method_id)
        if choice is not None and choice.applicable:
            return method_id
    reasons = "; ".join(
        f"{method_id}: {choices[method_id].reason}"
        for method_id in ("d2_diagonal", "svd_dilation")
        if method_id in choices
    )
    raise ValueError(f"No supported input block-encoding builder is compatible. {reasons}")


def _require_verified_input(result: DesktopBuildResult, name: str) -> None:
    if result.status != "verified_within_tolerance":
        raise RuntimeError(
            f"Input matrix {name} did not pass source and transpiled verification: "
            f"{result.status}; source={result.source_verification.status}; "
            f"transpiled={result.transpiled_verification.status}."
        )


def _target_qubits(
    encoding: BlockEncoding,
    system_wires: tuple[int, ...],
    work_wires: tuple[int, ...],
) -> tuple[int, ...]:
    mapped: list[int | None] = [None] * encoding.circuit.num_qubits
    for logical_index, circuit_index in enumerate(encoding.system_qubits):
        mapped[circuit_index] = system_wires[logical_index]
    for ancilla_index, circuit_index in enumerate(encoding.ancilla_qubits):
        mapped[circuit_index] = work_wires[ancilla_index]
    if any(wire is None for wire in mapped):
        raise ValueError("An input block encoding has an incomplete qubit partition.")
    return tuple(int(wire) for wire in mapped)


def _make_select_circuit(
    encoding_a: BlockEncoding,
    encoding_b: BlockEncoding,
    *,
    system_qubits: tuple[int, ...],
    selection_qubit: int,
    work_qubits: tuple[int, ...],
    total_qubits: int,
) -> QuantumCircuit:
    select = QuantumCircuit(total_qubits, name="SELECT(U_A,U_B)")
    for label, encoding, branch in (
        ("A", encoding_a, 0),
        ("B", encoding_b, 1),
    ):
        try:
            gate = encoding.circuit.to_gate(label=f"U_{label}")
            controlled = gate.control(
                1,
                label=f"select_U_{label}",
                ctrl_state=branch,
                annotated=False,
            )
        except (CircuitError, ValueError) as error:
            raise ValueError(
                f"Input circuit U_{label} cannot be used as a controlled unitary."
            ) from error
        mapped = _target_qubits(encoding, system_qubits, work_qubits)
        select.append(controlled, [selection_qubit, *mapped])
    return select


def _metrics(
    circuit: QuantumCircuit,
    system_qubits: tuple[int, ...],
    ancilla_qubits: tuple[int, ...],
) -> DesktopCircuitMetrics:
    counts = tuple(
        sorted((str(name), int(count)) for name, count in circuit.count_ops().items())
    )
    one_qubit = two_qubit = multi_qubit = 0
    non_gate_names = {"barrier", "measure", "reset", "delay"}
    for instruction in circuit.data:
        operation = instruction.operation
        if operation.name in non_gate_names:
            continue
        arity = int(operation.num_qubits)
        if arity == 1:
            one_qubit += 1
        elif arity == 2:
            two_qubit += 1
        elif arity > 2:
            multi_qubit += 1
    return DesktopCircuitMetrics(
        qubits=circuit.num_qubits,
        system_qubits=len(system_qubits),
        ancilla_qubits=len(ancilla_qubits),
        gate_counts=counts,
        one_qubit_gates=one_qubit,
        two_qubit_gates=two_qubit,
        multi_qubit_gates=multi_qubit,
        depth=circuit.depth(),
        two_qubit_depth=circuit.depth(
            filter_function=lambda instruction: len(instruction.qubits) == 2
        ),
        size=circuit.size(),
    )


def build_quantum_addition(
    matrix_a: ArrayLike,
    matrix_b: ArrayLike,
    *,
    benchmark_config: BenchmarkConfig = BenchmarkConfig(
        basis_gates=("rz", "sx", "x", "cx")
    ),
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = 9,
) -> QuantumAdditionResult:
    """Construct ``A + B`` by LCU from two independently built encodings.

    The positive LCU weights are ``alpha_A / (alpha_A + alpha_B)`` and
    ``alpha_B / (alpha_A + alpha_B)``. The selection qubit is prepared,
    controls ``U_A`` on zero and ``U_B`` on one, then is unprepared. Input
    circuits keep their existing logical system/ancilla partitions; unused
    work ancillas are idle in the shorter branch. Exactness is not certified
    because the selection rotation is synthesized from floating-point angles.
    """
    started = perf_counter()
    values_a = _validated_matrix(matrix_a, "matrix_a")
    values_b = _validated_matrix(matrix_b, "matrix_b")
    if values_a.shape != values_b.shape:
        raise ValueError(
            f"Matrix dimensions must match for addition: "
            f"{values_a.shape} and {values_b.shape}."
        )
    if not math.isfinite(verification_tolerance) or verification_tolerance < 0.0:
        raise ValueError("verification_tolerance must be finite and non-negative.")
    if not isinstance(max_dense_qubits, int) or isinstance(max_dense_qubits, bool):
        raise TypeError("max_dense_qubits must be an integer.")
    if not 1 <= max_dense_qubits <= 9:
        raise ValueError("max_dense_qubits must be between 1 and 9.")
    with np.errstate(over="ignore", invalid="ignore"):
        values_sum = values_a + values_b
    if not np.all(np.isfinite(values_sum)):
        raise ValueError("A + B is not finite in complex128.")

    method_a = _select_source_builder(values_a, max_dense_qubits=max_dense_qubits)
    method_b = _select_source_builder(values_b, max_dense_qubits=max_dense_qubits)
    result_a = build_block_encoding(
        values_a,
        method_a,
        benchmark_config=benchmark_config,
        verification_tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    result_b = build_block_encoding(
        values_b,
        method_b,
        benchmark_config=benchmark_config,
        verification_tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    _require_verified_input(result_a, "A")
    _require_verified_input(result_b, "B")

    alpha_sum = result_a.encoding.alpha + result_b.encoding.alpha
    if not math.isfinite(alpha_sum) or alpha_sum <= 0.0:
        raise ValueError("The LCU normalization alpha_A + alpha_B is not finite and positive.")
    if len(result_a.encoding.system_qubits) != len(result_b.encoding.system_qubits):
        raise ValueError("Input encodings have incompatible logical system registers.")

    num_system = len(result_a.encoding.system_qubits)
    num_work_ancillas = max(
        len(result_a.encoding.ancilla_qubits),
        len(result_b.encoding.ancilla_qubits),
    )
    total_qubits = num_system + 1 + num_work_ancillas
    if total_qubits > max_dense_qubits:
        raise ValueError(
            f"The LCU circuit requires {total_qubits} qubits "
            f"(system={num_system}, selection=1, work ancillas={num_work_ancillas}); "
            f"dense verification is limited to {max_dense_qubits}."
        )

    system_qubits = tuple(range(num_system))
    selection_qubit = num_system
    work_qubits = tuple(range(num_system + 1, total_qubits))
    ancilla_qubits = (selection_qubit, *work_qubits)
    weight_b = result_b.encoding.alpha / alpha_sum
    theta = 2.0 * math.asin(math.sqrt(weight_b))

    preparation = QuantumCircuit(total_qubits, name="PREP")
    preparation.ry(theta, selection_qubit)
    select = _make_select_circuit(
        result_a.encoding,
        result_b.encoding,
        system_qubits=system_qubits,
        selection_qubit=selection_qubit,
        work_qubits=work_qubits,
        total_qubits=total_qubits,
    )
    unpreparation = QuantumCircuit(total_qubits, name="PREP†")
    unpreparation.ry(-theta, selection_qubit)
    circuit = QuantumCircuit(total_qubits, name="LCU(A+B)")
    circuit.compose(preparation, inplace=True)
    circuit.compose(select, inplace=True)
    circuit.compose(unpreparation, inplace=True)

    source_verification = verify_block_encoding(
        circuit,
        values_sum,
        alpha_sum,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    transpilation_started = perf_counter()
    transpiled_circuit = transpile(
        circuit,
        basis_gates=list(benchmark_config.basis_gates),
        optimization_level=benchmark_config.optimization_level,
        seed_transpiler=benchmark_config.seed_transpiler,
    )
    transpilation_seconds = perf_counter() - transpilation_started
    transpiled_verification = verify_block_encoding(
        transpiled_circuit,
        values_sum,
        alpha_sum,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        tolerance=verification_tolerance,
        max_dense_qubits=max_dense_qubits,
    )
    statuses = (source_verification.status, transpiled_verification.status)
    status: Literal["verified_within_tolerance", "failed", "impossible"]
    if "impossible" in statuses:
        status = "impossible"
    elif all(value == "verified_within_tolerance" for value in statuses):
        status = "verified_within_tolerance"
    else:
        status = "failed"
    warnings = tuple(
        dict.fromkeys(
            (
                *source_verification.warnings,
                *transpiled_verification.warnings,
                "LCU synthesis uses a floating-point selection rotation; "
                "no certified error bound or exactness proof is claimed.",
            )
        )
    )
    return QuantumAdditionResult(
        matrix_a=values_a.copy(),
        matrix_b=values_b.copy(),
        matrix_sum=values_sum.copy(),
        encoding_a=result_a,
        encoding_b=result_b,
        circuit=circuit,
        transpiled_circuit=transpiled_circuit,
        preparation_circuit=preparation,
        select_circuit=select,
        unpreparation_circuit=unpreparation,
        alpha_theoretical=alpha_sum,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        source_verification=source_verification,
        transpiled_verification=transpiled_verification,
        source_metrics=_metrics(circuit, system_qubits, ancilla_qubits),
        transpiled_metrics=_metrics(
            transpiled_circuit, system_qubits, ancilla_qubits
        ),
        benchmark_config=benchmark_config,
        status=status,
        exact=False,
        error_bound_abs=None,
        warnings=warnings,
    )


__all__ = ["QuantumAdditionResult", "build_quantum_addition"]
