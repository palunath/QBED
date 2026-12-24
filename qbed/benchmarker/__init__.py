"""Reproducible circuit construction and resource measurements."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Literal

from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile

from qbed.builders.d2_diagonal import (
    ApproximationReport,
    build_diagonal_block_encoding,
)
from qbed.verifier import VerificationReport, block_error_bound, verify_block_encoding


@dataclass(frozen=True)
class BenchmarkConfig:
    """Reproducibility settings for Qiskit transpilation."""

    seed_transpiler: int = 0
    optimization_level: int = 0
    basis_gates: tuple[str, ...] = ("ry", "rz", "cx", "x")

    def __post_init__(self) -> None:
        if self.seed_transpiler < 0:
            raise ValueError("seed_transpiler must be non-negative.")
        if self.optimization_level not in (0, 1, 2, 3):
            raise ValueError("optimization_level must be in [0, 3].")
        if not self.basis_gates or len(set(self.basis_gates)) != len(self.basis_gates):
            raise ValueError("basis_gates must be non-empty and contain no duplicates.")


@dataclass(frozen=True)
class BenchmarkMetrics:
    """Measured circuit resources and numerical verification results."""

    qubits: int
    source_gate_counts: tuple[tuple[str, int], ...]
    transpiled_gate_counts: tuple[tuple[str, int], ...]
    source_depth: int
    transpiled_depth: int
    source_two_qubit_depth: int
    transpiled_two_qubit_depth: int
    source_size: int
    transpiled_size: int
    construction_seconds: float
    classical_preprocessing_seconds: float
    circuit_synthesis_seconds: float
    transpilation_seconds: float
    source_verification_error: float | None
    transpiled_verification_error: float | None
    source_verification_status: str
    transpiled_verification_status: str
    seed_transpiler: int
    optimization_level: int
    basis_gates: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class BenchmarkRun:
    """A D2 circuit pair, construction report, verification, and metrics."""

    circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit
    alpha: float
    approximation_report: ApproximationReport
    verification: VerificationReport
    transpiled_verification: VerificationReport
    metrics: BenchmarkMetrics


def _two_qubit_depth(circuit: QuantumCircuit) -> int:
    return circuit.depth(
        filter_function=lambda instruction: len(instruction.qubits) == 2
    )


def _sorted_gate_counts(circuit: QuantumCircuit) -> tuple[tuple[str, int], ...]:
    return tuple(
        sorted(
            (str(name), int(count))
            for name, count in circuit.count_ops().items()
        )
    )


def benchmark_d2(
    matrix: ArrayLike,
    *,
    mode: Literal["exact", "approximate"] = "exact",
    tolerance: float = 0.0,
    rotation_tolerance: float = 0.0,
    config: BenchmarkConfig = BenchmarkConfig(),
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = 9,
) -> BenchmarkRun:
    """Build, transpile, verify, and benchmark a D2 circuit reproducibly."""
    construction_started = perf_counter()
    circuit, alpha, approximation = build_diagonal_block_encoding(
        matrix,
        mode=mode,
        tolerance=tolerance,
        rotation_tolerance=rotation_tolerance,
        return_report=True,
    )
    construction_seconds = perf_counter() - construction_started

    transpilation_started = perf_counter()
    transpiled_circuit = transpile(
        circuit,
        basis_gates=list(config.basis_gates),
        optimization_level=config.optimization_level,
        seed_transpiler=config.seed_transpiler,
    )
    transpilation_seconds = perf_counter() - transpilation_started

    system_qubits = tuple(range(circuit.num_qubits - 1))
    ancilla_qubits = (circuit.num_qubits - 1,)
    theoretical_bound = block_error_bound(alpha, approximation)
    verification = verify_block_encoding(
        circuit,
        matrix,
        alpha,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=theoretical_bound,
        max_dense_qubits=max_dense_qubits,
    )
    transpiled_verification = verify_block_encoding(
        transpiled_circuit,
        matrix,
        alpha,
        system_qubits=system_qubits,
        ancilla_qubits=ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=theoretical_bound,
        max_dense_qubits=max_dense_qubits,
    )

    metrics = BenchmarkMetrics(
        qubits=circuit.num_qubits,
        source_gate_counts=_sorted_gate_counts(circuit),
        transpiled_gate_counts=_sorted_gate_counts(transpiled_circuit),
        source_depth=circuit.depth(),
        transpiled_depth=transpiled_circuit.depth(),
        source_two_qubit_depth=_two_qubit_depth(circuit),
        transpiled_two_qubit_depth=_two_qubit_depth(transpiled_circuit),
        source_size=circuit.size(),
        transpiled_size=transpiled_circuit.size(),
        construction_seconds=construction_seconds,
        classical_preprocessing_seconds=approximation.classical_preprocessing_seconds,
        circuit_synthesis_seconds=approximation.circuit_synthesis_seconds,
        transpilation_seconds=transpilation_seconds,
        source_verification_error=verification.block_error,
        transpiled_verification_error=transpiled_verification.block_error,
        source_verification_status=verification.status,
        transpiled_verification_status=transpiled_verification.status,
        seed_transpiler=config.seed_transpiler,
        optimization_level=config.optimization_level,
        basis_gates=config.basis_gates,
    )
    return BenchmarkRun(
        circuit=circuit,
        transpiled_circuit=transpiled_circuit,
        alpha=alpha,
        approximation_report=approximation,
        verification=verification,
        transpiled_verification=transpiled_verification,
        metrics=metrics,
    )


from qbed.benchmarker.comparison import (
    CandidateOutcome,
    CandidateRequest,
    CandidateRun,
    ComparisonConfig,
    ComparisonRun,
    MethodBenchmark,
    pareto_front,
    run_candidates,
    run_method_comparison,
)
from qbed.benchmarker.matrix_families import MatrixCase, generate_matrix_families
from qbed.benchmarker.metrics import (
    alpha_over_spectral_norm,
    counting_lower_bound_two_qubit_gates,
    generic_block_parameters,
    spectral_norm,
    two_qubit_gate_count,
)


__all__ = [
    "BenchmarkConfig",
    "BenchmarkMetrics",
    "BenchmarkRun",
    "CandidateOutcome",
    "CandidateRequest",
    "CandidateRun",
    "alpha_over_spectral_norm",
    "ComparisonConfig",
    "ComparisonRun",
    "MatrixCase",
    "MethodBenchmark",
    "benchmark_d2",
    "counting_lower_bound_two_qubit_gates",
    "generic_block_parameters",
    "generate_matrix_families",
    "pareto_front",
    "run_candidates",
    "run_method_comparison",
    "spectral_norm",
    "two_qubit_gate_count",
]