"""Application-layer orchestration of existing QBED builders and verifier."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.metadata
import math
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile

from qbed.benchmarker import BenchmarkConfig
from qbed.builders import build_circulant_block_encoding
from qbed.builders import transform_block_encoding
from qbed.builders import validate_circulant_matrix
from qbed.core import Applicability, BlockEncoding, get_builder, registered_builders
from qbed.verifier import VerificationReport, verify_block_encoding


@dataclass(frozen=True)
class DesktopCircuitMetrics:
    """Logical circuit costs, kept separate from any hardware cost claim."""

    qubits: int
    system_qubits: int
    ancilla_qubits: int
    gate_counts: tuple[tuple[str, int], ...]
    one_qubit_gates: int
    two_qubit_gates: int
    multi_qubit_gates: int
    depth: int
    two_qubit_depth: int
    size: int


@dataclass(frozen=True)
class DesktopBuildResult:
    """A QBED encoding with independent source/transpiled checks and costs."""

    encoding: BlockEncoding
    target_matrix: np.ndarray
    source_verification: VerificationReport
    transpiled_circuit: QuantumCircuit
    transpiled_verification: VerificationReport
    source_metrics: DesktopCircuitMetrics
    transpiled_metrics: DesktopCircuitMetrics
    construction_seconds: float
    transpilation_seconds: float
    qiskit_version: str
    benchmark_config: BenchmarkConfig
    status: Literal["verified_within_tolerance", "failed", "impossible"]
    method_diagnostics: dict[str, object]
    warnings: tuple[str, ...]


@dataclass(frozen=True)
class DesktopMethodChoice:
    """Compatibility result used to explain available GUI methods."""

    method_id: str
    name: str
    applicable: bool
    reason: str
    required_qubits: int | None


def _validated_square(matrix: ArrayLike) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError("Block encoding requires a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("The target matrix must contain real or complex values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("The target matrix must be finite in complex128.")
    return values


def _metrics(
    circuit: QuantumCircuit, encoding: BlockEncoding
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
        system_qubits=len(encoding.system_qubits),
        ancilla_qubits=len(encoding.ancilla_qubits),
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


def _verification_status(
    source: VerificationReport, transpiled: VerificationReport
) -> Literal["verified_within_tolerance", "failed", "impossible"]:
    if source.status == "impossible" or transpiled.status == "impossible":
        return "impossible"
    if (
        source.status == "verified_within_tolerance"
        and transpiled.status == "verified_within_tolerance"
    ):
        return "verified_within_tolerance"
    return "failed"


def available_methods(
    matrix: ArrayLike, *, max_dense_qubits: int = 9
) -> tuple[DesktopMethodChoice, ...]:
    """Report executable builder compatibility without ranking methods."""
    values = _validated_square(matrix)
    choices: list[DesktopMethodChoice] = []
    for builder in registered_builders():
        assessment = builder.assess(values)
        applicable = assessment.applicable
        reason = assessment.reason
        if (
            applicable
            and assessment.required_qubits is not None
            and assessment.required_qubits > max_dense_qubits
        ):
            applicable = False
            reason = (
                f"Requires {assessment.required_qubits} qubits; dense "
                f"verification is limited to {max_dense_qubits}."
            )
        choices.append(
            DesktopMethodChoice(
                method_id=builder.method_id,
                name=builder.name,
                applicable=applicable,
                reason=reason,
                required_qubits=assessment.required_qubits,
            )
        )
    try:
        validation = validate_circulant_matrix(values)
        required_qubits = (values.shape[0] - 1).bit_length() + 1
        applicable = validation.exact_circulant and required_qubits <= max_dense_qubits
        reason = (
            "Exact power-of-two circulant input."
            if applicable
            else "Requires exact circulant structure and the dense qubit limit."
        )
    except (TypeError, ValueError, FloatingPointError) as error:
        applicable = False
        required_qubits = None
        reason = str(error)
    choices.append(
        DesktopMethodChoice(
            method_id="circulant_fourier",
            name="Circulant / Fourier (E8.3)",
            applicable=applicable,
            reason=reason,
            required_qubits=required_qubits,
        )
    )
    return tuple(choices)


def build_block_encoding(
    matrix: ArrayLike,
    method_id: str,
    *,
    benchmark_config: BenchmarkConfig = BenchmarkConfig(
        basis_gates=("rz", "sx", "x", "cx")
    ),
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = 9,
    d2_mode: Literal["exact", "approximate"] = "exact",
    d2_tolerance: float = 0.0,
    d2_rotation_tolerance: float = 0.0,
    fable_compression_threshold: float = 0.0,
    svd_seed: int = 0,
    left: ArrayLike | None = None,
    right: ArrayLike | None = None,
    source_method_id: str = "svd_dilation",
) -> DesktopBuildResult:
    """Build through an existing builder and independently verify both circuits."""
    values = _validated_square(matrix)
    if not math.isfinite(verification_tolerance) or verification_tolerance < 0.0:
        raise ValueError("verification_tolerance must be finite and non-negative.")
    if not 1 <= max_dense_qubits <= 9:
        raise ValueError("max_dense_qubits must be between 1 and 9.")

    started = perf_counter()
    if method_id == "unitary_transform":
        if left is None or right is None:
            raise ValueError("E8.1 requires both left and right unitary matrices.")
        left_values = _validated_square(left)
        right_values = _validated_square(right)
        if left_values.shape != values.shape or right_values.shape != values.shape:
            raise ValueError(
                "E8.1 left/right matrices must match the target matrix dimensions."
            )
        source_matrix = left_values.conj().T @ values @ right_values
        source_result = build_block_encoding(
            source_matrix,
            source_method_id,
            benchmark_config=benchmark_config,
            verification_tolerance=verification_tolerance,
            max_dense_qubits=max_dense_qubits,
            d2_mode=d2_mode,
            d2_tolerance=d2_tolerance,
            d2_rotation_tolerance=d2_rotation_tolerance,
            fable_compression_threshold=fable_compression_threshold,
            svd_seed=svd_seed,
        )
        transformed = transform_block_encoding(
            source_result.encoding,
            source_matrix,
            values,
            left_values,
            right_values,
            verification_tolerance=verification_tolerance,
            max_dense_qubits=max_dense_qubits,
        )
        transpilation_started = perf_counter()
        transpiled_circuit = transpile(
            transformed.encoding.circuit,
            basis_gates=list(benchmark_config.basis_gates),
            optimization_level=benchmark_config.optimization_level,
            seed_transpiler=benchmark_config.seed_transpiler,
        )
        transpilation_seconds = perf_counter() - transpilation_started
        transpiled_verification = verify_block_encoding(
            transpiled_circuit,
            values,
            transformed.encoding.alpha,
            system_qubits=transformed.encoding.system_qubits,
            ancilla_qubits=transformed.encoding.ancilla_qubits,
            tolerance=verification_tolerance,
            max_dense_qubits=max_dense_qubits,
        )
        status = _verification_status(
            transformed.final_verification, transpiled_verification
        )
        if transformed.status == "failed":
            status = "failed"
        warnings = tuple(
            dict.fromkeys(
                (
                    *source_result.warnings,
                    *transformed.encoding.warnings,
                    *transformed.final_verification.warnings,
                    *transpiled_verification.warnings,
                )
            )
        )
        transform_diagnostics = asdict(transformed.diagnostics)
        transform_diagnostics["incoming_source_verification"] = {
            "status": transformed.source_verification.status,
            "unitarity_error": transformed.source_verification.unitarity_error,
            "block_error_abs": transformed.source_verification.block_error,
            "tolerance": transformed.source_verification.tolerance,
        }
        return DesktopBuildResult(
            encoding=transformed.encoding,
            target_matrix=values.copy(),
            source_verification=transformed.final_verification,
            transpiled_circuit=transpiled_circuit,
            transpiled_verification=transpiled_verification,
            source_metrics=_metrics(
                transformed.encoding.circuit, transformed.encoding
            ),
            transpiled_metrics=_metrics(transpiled_circuit, transformed.encoding),
            construction_seconds=perf_counter() - started,
            transpilation_seconds=transpilation_seconds,
            qiskit_version=importlib.metadata.version("qiskit"),
            benchmark_config=benchmark_config,
            status=status,
            method_diagnostics=transform_diagnostics,
            warnings=warnings,
        )
    if method_id == "circulant_fourier":
        circulant = build_circulant_block_encoding(
            values,
            diagonal_mode=d2_mode,
            diagonal_tolerance=d2_tolerance,
            rotation_tolerance=d2_rotation_tolerance,
            verification_tolerance=verification_tolerance,
            max_dense_qubits=max_dense_qubits,
            transpile_basis_gates=benchmark_config.basis_gates,
            transpile_optimization_level=benchmark_config.optimization_level,
            seed_transpiler=benchmark_config.seed_transpiler,
        )
        source_metrics = _metrics(circulant.encoding.circuit, circulant.encoding)
        transpiled_metrics = _metrics(
            circulant.transpiled_circuit, circulant.encoding
        )
        warnings = tuple(
            dict.fromkeys(
                (
                    *circulant.encoding.warnings,
                    *circulant.source_verification.warnings,
                    *circulant.final_verification.warnings,
                    *circulant.transpiled_verification.warnings,
                )
            )
        )
        return DesktopBuildResult(
            encoding=circulant.encoding,
            target_matrix=values.copy(),
            source_verification=circulant.final_verification,
            transpiled_circuit=circulant.transpiled_circuit,
            transpiled_verification=circulant.transpiled_verification,
            source_metrics=source_metrics,
            transpiled_metrics=transpiled_metrics,
            construction_seconds=circulant.resources.construction_seconds,
            transpilation_seconds=circulant.resources.transpilation_seconds,
            qiskit_version=importlib.metadata.version("qiskit"),
            benchmark_config=benchmark_config,
            status=circulant.status,
            method_diagnostics=asdict(circulant.diagnostics),
            warnings=warnings,
        )

    builder = get_builder(method_id)
    assessment: Applicability = builder.assess(values)
    if method_id != "d2_diagonal" or d2_mode == "exact":
        if not assessment.applicable:
            raise ValueError(f"{builder.name} is incompatible: {assessment.reason}")
    if (
        assessment.required_qubits is not None
        and assessment.required_qubits > max_dense_qubits
    ):
        raise ValueError(
            f"{builder.name} requires {assessment.required_qubits} qubits; "
            f"dense verification is limited to {max_dense_qubits}."
        )

    options: dict[str, object]
    if method_id == "d2_diagonal":
        options = {
            "mode": d2_mode,
            "tolerance": d2_tolerance,
            "rotation_tolerance": d2_rotation_tolerance,
        }
    elif method_id == "fable":
        options = {
            "compression_threshold": fable_compression_threshold,
            "max_total_qubits": max_dense_qubits,
        }
    elif method_id == "svd_dilation":
        options = {"seed": svd_seed}
    else:
        options = {}
    encoding = builder.build(values, **options)
    construction_seconds = perf_counter() - started
    source_verification = verify_block_encoding(
        encoding.circuit,
        values,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=encoding.error_bound,
        max_dense_qubits=max_dense_qubits,
    )

    transpilation_started = perf_counter()
    transpiled_circuit = transpile(
        encoding.circuit,
        basis_gates=list(benchmark_config.basis_gates),
        optimization_level=benchmark_config.optimization_level,
        seed_transpiler=benchmark_config.seed_transpiler,
    )
    transpilation_seconds = perf_counter() - transpilation_started
    transpiled_verification = verify_block_encoding(
        transpiled_circuit,
        values,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=encoding.error_bound,
        max_dense_qubits=max_dense_qubits,
    )
    status = _verification_status(source_verification, transpiled_verification)
    warnings = tuple(
        dict.fromkeys(
            (
                *encoding.warnings,
                *source_verification.warnings,
                *transpiled_verification.warnings,
            )
        )
    )
    return DesktopBuildResult(
        encoding=encoding,
        target_matrix=values.copy(),
        source_verification=source_verification,
        transpiled_circuit=transpiled_circuit,
        transpiled_verification=transpiled_verification,
        source_metrics=_metrics(encoding.circuit, encoding),
        transpiled_metrics=_metrics(transpiled_circuit, encoding),
        construction_seconds=construction_seconds,
        transpilation_seconds=transpilation_seconds,
        qiskit_version=importlib.metadata.version("qiskit"),
        benchmark_config=benchmark_config,
        status=status,
        method_diagnostics=dict(encoding.parameters),
        warnings=warnings,
    )


__all__ = [
    "DesktopBuildResult",
    "DesktopCircuitMetrics",
    "DesktopMethodChoice",
    "available_methods",
    "build_block_encoding",
]
