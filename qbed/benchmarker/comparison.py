"""Reproducible, compatibility-gated comparisons of integrated methods."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import math
import platform
from time import perf_counter
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile

from qbed.benchmarker import BenchmarkConfig, _sorted_gate_counts, _two_qubit_depth
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.builders.fable_adapter import (
    build_fable_block_encoding,
)
from qbed.discovery import MatrixAnalysisConfig
from qbed.discovery.strategy_selector import (
    StrategyAssessment,
    select_strategies,
)
from qbed.verifier import VerificationReport, block_error_bound, verify_block_encoding


_MAX_DENSE_VERIFICATION_QUBITS = 9
_OBJECTIVES = {
    "alpha",
    "transpiled_size",
    "transpiled_depth",
    "transpiled_two_qubit_gate_count",
    "transpiled_verification_error",
    "construction_seconds",
    "transpilation_seconds",
}


@dataclass(frozen=True)
class ComparisonConfig:
    """Reproducibility settings and hard dense-verification resource cap."""

    benchmark: BenchmarkConfig = BenchmarkConfig(
        basis_gates=("rz", "sx", "x", "cx")
    )
    verification_tolerance: float = 1e-10
    max_dense_qubits: int = _MAX_DENSE_VERIFICATION_QUBITS
    fable_compression_threshold: float = 0.0
    matrix_analysis: MatrixAnalysisConfig = MatrixAnalysisConfig()

    def __post_init__(self) -> None:
        if not math.isfinite(self.verification_tolerance) or self.verification_tolerance < 0:
            raise ValueError("verification_tolerance must be finite and non-negative.")
        if not 1 <= self.max_dense_qubits <= _MAX_DENSE_VERIFICATION_QUBITS:
            raise ValueError(
                f"max_dense_qubits must be in [1, {_MAX_DENSE_VERIFICATION_QUBITS}]."
            )
        if (
            not math.isfinite(self.fable_compression_threshold)
            or self.fable_compression_threshold < 0.0
        ):
            raise ValueError(
                "fable_compression_threshold must be finite and non-negative."
            )


@dataclass(frozen=True)
class MethodBenchmark:
    """Measured resources and independent verification for one actual circuit."""

    method_id: str
    name: str
    alpha: float
    source_circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit
    source_gate_counts: tuple[tuple[str, int], ...]
    transpiled_gate_counts: tuple[tuple[str, int], ...]
    source_depth: int
    transpiled_depth: int
    source_two_qubit_gate_count: int
    transpiled_two_qubit_gate_count: int
    source_two_qubit_depth: int
    transpiled_two_qubit_depth: int
    source_size: int
    transpiled_size: int
    construction_seconds: float
    transpilation_seconds: float
    source_verification: VerificationReport
    transpiled_verification: VerificationReport
    implementation_version: str
    parameters: tuple[tuple[str, object], ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "name": self.name,
            "alpha": self.alpha,
            "source_gate_counts": self.source_gate_counts,
            "transpiled_gate_counts": self.transpiled_gate_counts,
            "source_depth": self.source_depth,
            "transpiled_depth": self.transpiled_depth,
            "source_two_qubit_gate_count": self.source_two_qubit_gate_count,
            "transpiled_two_qubit_gate_count": self.transpiled_two_qubit_gate_count,
            "source_two_qubit_depth": self.source_two_qubit_depth,
            "transpiled_two_qubit_depth": self.transpiled_two_qubit_depth,
            "source_size": self.source_size,
            "transpiled_size": self.transpiled_size,
            "construction_seconds": self.construction_seconds,
            "transpilation_seconds": self.transpilation_seconds,
            "implementation_version": self.implementation_version,
            "parameters": self.parameters,
            "source_verification": _verification_to_dict(self.source_verification),
            "transpiled_verification": _verification_to_dict(
                self.transpiled_verification
            ),
        }

    @property
    def transpiled_verification_error(self) -> float | None:
        return self.transpiled_verification.block_error


@dataclass(frozen=True)
class ComparisonRun:
    """One matrix, all compatibility findings, and every circuit actually run."""

    matrix: np.ndarray
    config: ComparisonConfig
    assessments: tuple[StrategyAssessment, ...]
    benchmarks: tuple[MethodBenchmark, ...]
    library_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.complex128, copy=True)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    def to_dict(self) -> dict[str, object]:
        return {
            "matrix_shape": list(self.matrix.shape),
            "config": {
                "benchmark": asdict(self.config.benchmark),
                "verification_tolerance": self.config.verification_tolerance,
                "max_dense_qubits": self.config.max_dense_qubits,
                "fable_compression_threshold": self.config.fable_compression_threshold,
                "matrix_analysis": asdict(self.config.matrix_analysis),
            },
            "assessments": [item.to_dict() for item in self.assessments],
            "benchmarks": [item.to_dict() for item in self.benchmarks],
            "library_versions": dict(self.library_versions),
        }


def _verification_to_dict(report: VerificationReport) -> dict[str, object]:
    return {
        "status": report.status,
        "unitarity_error": report.unitarity_error,
        "block_error": report.block_error,
        "relative_error": report.relative_error,
        "tolerance": report.tolerance,
        "alpha": report.alpha,
        "theoretical_error_bound": report.theoretical_error_bound,
        "theoretical_bound_covers_error": report.theoretical_bound_covers_error,
        "warnings": list(report.warnings),
    }


def _two_qubit_gate_count(circuit: QuantumCircuit) -> int:
    return sum(len(instruction.qubits) == 2 for instruction in circuit.data)


def _library_versions() -> tuple[tuple[str, str], ...]:
    versions = [("python", platform.python_version())]
    for package in ("numpy", "scipy", "qiskit", "qiskit-aer", "fable-circuits"):
        try:
            versions.append((package, version(package)))
        except PackageNotFoundError:
            versions.append((package, "not-installed"))
    return tuple(versions)


def _benchmark(
    method_id: str,
    name: str,
    circuit: QuantumCircuit,
    alpha: float,
    *,
    matrix: np.ndarray,
    system_qubits: tuple[int, ...],
    ancilla_qubits: tuple[int, ...],
    config: ComparisonConfig,
    construction_seconds: float,
    implementation_version: str,
    parameters: tuple[tuple[str, object], ...],
    theoretical_error_bound: float | None = None,
) -> MethodBenchmark:
    started = perf_counter()
    transpiled_circuit = transpile(
        circuit,
        basis_gates=list(config.benchmark.basis_gates),
        optimization_level=config.benchmark.optimization_level,
        seed_transpiler=config.benchmark.seed_transpiler,
    )
    transpilation_seconds = perf_counter() - started

    verification_args = {
        "system_qubits": system_qubits,
        "ancilla_qubits": ancilla_qubits,
        "tolerance": config.verification_tolerance,
        "max_dense_qubits": config.max_dense_qubits,
        "theoretical_error_bound": theoretical_error_bound,
    }
    source_verification = verify_block_encoding(
        circuit, matrix, alpha, **verification_args
    )
    transpiled_verification = verify_block_encoding(
        transpiled_circuit, matrix, alpha, **verification_args
    )
    return MethodBenchmark(
        method_id=method_id,
        name=name,
        alpha=float(alpha),
        source_circuit=circuit,
        transpiled_circuit=transpiled_circuit,
        source_gate_counts=_sorted_gate_counts(circuit),
        transpiled_gate_counts=_sorted_gate_counts(transpiled_circuit),
        source_depth=circuit.depth(),
        transpiled_depth=transpiled_circuit.depth(),
        source_two_qubit_gate_count=_two_qubit_gate_count(circuit),
        transpiled_two_qubit_gate_count=_two_qubit_gate_count(transpiled_circuit),
        source_two_qubit_depth=_two_qubit_depth(circuit),
        transpiled_two_qubit_depth=_two_qubit_depth(transpiled_circuit),
        source_size=circuit.size(),
        transpiled_size=transpiled_circuit.size(),
        construction_seconds=construction_seconds,
        transpilation_seconds=transpilation_seconds,
        source_verification=source_verification,
        transpiled_verification=transpiled_verification,
        implementation_version=implementation_version,
        parameters=parameters,
    )


def run_method_comparison(
    matrix: ArrayLike,
    *,
    method_ids: Iterable[str] | None = None,
    config: ComparisonConfig = ComparisonConfig(),
) -> ComparisonRun:
    """Benchmark only integrated compatible methods; always verify independently."""
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError("Comparison requires a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("Comparison requires numeric matrix entries.")
    values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("Comparison requires finite matrix entries.")

    selected_ids = None if method_ids is None else tuple(method_ids)
    assessments = select_strategies(
        values,
        config=config.matrix_analysis,
        max_dense_qubits=config.max_dense_qubits,
        method_ids=selected_ids,
    )
    requested_ids = (
        {item.method_id for item in assessments if item.runnable}
        if selected_ids is None
        else set(selected_ids)
    )
    assessment_by_id = {item.method_id: item for item in assessments}
    benchmarks: list[MethodBenchmark] = []
    for method_id in ("d2_diagonal", "fable"):
        if method_id not in requested_ids:
            continue
        assessment = assessment_by_id.get(method_id)
        if assessment is None:
            continue
        if not assessment.runnable:
            continue
        if method_id == "d2_diagonal":
            started = perf_counter()
            circuit, alpha, approximation = build_diagonal_block_encoding(
                values, return_report=True
            )
            construction_seconds = perf_counter() - started
            error_bound = block_error_bound(alpha, approximation)
            benchmark = _benchmark(
                method_id,
                assessment.name,
                circuit,
                alpha,
                matrix=values,
                system_qubits=tuple(range(circuit.num_qubits - 1)),
                ancilla_qubits=(circuit.num_qubits - 1,),
                config=config,
                construction_seconds=construction_seconds,
                implementation_version="QBED",
                parameters=(("mode", "exact"),),
                theoretical_error_bound=error_bound,
            )
        else:
            construction_started = perf_counter()
            build = build_fable_block_encoding(
                values,
                compression_threshold=config.fable_compression_threshold,
                max_total_qubits=config.max_dense_qubits,
            )
            construction_seconds = perf_counter() - construction_started
            benchmark = _benchmark(
                method_id,
                assessment.name,
                build.circuit,
                build.alpha,
                matrix=values,
                system_qubits=build.system_qubits,
                ancilla_qubits=build.ancilla_qubits,
                config=config,
                construction_seconds=construction_seconds,
                implementation_version=build.package_version,
                parameters=(
                    ("compression_threshold", build.compression_threshold),
                    ("package_scale", build.package_scale),
                    ("padded_dimension", build.padded_dimension),
                    ("upstream_construction_seconds", build.construction_seconds),
                ),
            )
        benchmarks.append(benchmark)

    return ComparisonRun(
        matrix=values,
        config=config,
        assessments=assessments,
        benchmarks=tuple(benchmarks),
        library_versions=_library_versions(),
    )


def pareto_front(
    benchmarks: Iterable[MethodBenchmark],
    *,
    objectives: Iterable[str],
    tolerance: float = 1e-12,
) -> tuple[MethodBenchmark, ...]:
    """Return verified non-dominated runs for explicitly selected minimization goals."""
    objective_names = tuple(objectives)
    if not objective_names or len(set(objective_names)) != len(objective_names):
        raise ValueError("Select one or more distinct Pareto objectives.")
    unknown = set(objective_names).difference(_OBJECTIVES)
    if unknown:
        raise ValueError(f"Unknown Pareto objectives: {', '.join(sorted(unknown))}.")
    if not math.isfinite(tolerance) or tolerance < 0.0:
        raise ValueError("Pareto tolerance must be finite and non-negative.")

    eligible = []
    for benchmark in benchmarks:
        values = tuple(
            benchmark.transpiled_verification_error
            if name == "transpiled_verification_error"
            else getattr(benchmark, name)
            for name in objective_names
        )
        if benchmark.transpiled_verification.status != "verified_within_tolerance":
            continue
        if any(value is None or not math.isfinite(float(value)) for value in values):
            continue
        eligible.append((benchmark, tuple(float(value) for value in values)))

    front = []
    for candidate, candidate_values in eligible:
        dominated = any(
            all(other <= own + tolerance for other, own in zip(values, candidate_values))
            and any(other < own - tolerance for other, own in zip(values, candidate_values))
            for other_benchmark, values in eligible
            if other_benchmark.method_id != candidate.method_id
        )
        if not dominated:
            front.append(candidate)
    return tuple(sorted(front, key=lambda item: item.method_id))


__all__ = [
    "ComparisonConfig",
    "ComparisonRun",
    "MethodBenchmark",
    "pareto_front",
    "run_method_comparison",
]
