"""Reproducible, compatibility-gated comparisons of integrated methods."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
import hashlib
import json
import math
import platform
from time import perf_counter
from typing import Iterable, Mapping

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, transpile

from qbed.benchmarker import BenchmarkConfig, _sorted_gate_counts, _two_qubit_depth
from qbed.benchmarker.metrics import (
    alpha_over_spectral_norm,
    spectral_norm,
    two_qubit_gate_count as _two_qubit_gate_count,
)
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.builders.fable_adapter import (
    build_fable_block_encoding,
)
from qbed.core import (
    Applicability,
    BlockEncoding,
    Builder,
    get_builder,
    registered_builders,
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
    "alpha_over_spectral_norm",
    "alpha_weighted_two_qubit_count",
    "total_qubits",
    "transpiled_size",
    "transpiled_depth",
    "transpiled_two_qubit_gate_count",
    "transpiled_verification_error",
    "construction_seconds",
    "transpilation_seconds",
}


def _canonical_parameter_value(value: object) -> object:
    """Normalize builder options to a deterministic, JSON-compatible value."""
    if isinstance(value, np.generic):
        dtype = value.dtype.newbyteorder("<").str
        if value.dtype.kind == "b":
            native_value: object = bool(value)
        elif value.dtype.kind in "iu":
            native_value = int(value)
        elif value.dtype.kind == "f":
            native_value = float(value)
        elif value.dtype.kind == "c":
            native_value = complex(value)
        else:
            raise TypeError(
                f"Candidate option scalar dtype {value.dtype} is not supported."
            )
        return {
            "__numpy_scalar__": {
                "dtype": dtype,
                "value": _canonical_parameter_value(native_value),
            }
        }
    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError("Candidate options must not contain non-finite floats.")
        return value
    if isinstance(value, complex):
        if not math.isfinite(value.real) or not math.isfinite(value.imag):
            raise ValueError("Candidate options must not contain non-finite complex values.")
        return {"__complex__": [value.real, value.imag]}
    if isinstance(value, np.ndarray):
        if value.dtype.kind not in "biufc":
            raise TypeError("Candidate option arrays must have numeric dtypes.")
        dtype = value.dtype.newbyteorder("<").str
        return {
            "__numpy_array__": {
                "dtype": dtype,
                "shape": list(value.shape),
                "values": _canonical_parameter_value(value.tolist()),
            }
        }
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise TypeError("Candidate option mapping keys must be strings.")
        return {
            "__mapping__": [
                [key, _canonical_parameter_value(value[key])]
                for key in sorted(value)
            ]
        }
    if isinstance(value, tuple):
        return {
            "__tuple__": [
                _canonical_parameter_value(item) for item in value
            ]
        }
    if isinstance(value, list):
        return [_canonical_parameter_value(item) for item in value]
    raise TypeError(
        f"Candidate option value of type {type(value).__name__} "
        "has no canonical representation."
    )


def _canonical_options_json(
    options: Mapping[str, object] | tuple[tuple[str, object], ...]
) -> str:
    pairs = tuple(options.items()) if isinstance(options, Mapping) else tuple(options)
    keys = [key for key, _ in pairs]
    if any(not isinstance(key, str) for key in keys):
        raise TypeError("Parameter names must be strings.")
    if len(keys) != len(set(keys)):
        raise ValueError("Parameter names must be unique.")
    values = dict(pairs)
    normalized = _canonical_parameter_value(values)
    return json.dumps(
        normalized,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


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
    transpiled_verification_tolerance: float | None = None

    def __post_init__(self) -> None:
        if not math.isfinite(self.verification_tolerance) or self.verification_tolerance < 0:
            raise ValueError("verification_tolerance must be finite and non-negative.")
        if self.transpiled_verification_tolerance is not None and (
            not math.isfinite(self.transpiled_verification_tolerance)
            or self.transpiled_verification_tolerance < 0.0
        ):
            raise ValueError(
                "transpiled_verification_tolerance must be finite and non-negative."
            )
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
    variant: str = ""
    total_qubits: int | None = None
    ancilla_count: int | None = None
    spectral_norm: float | None = None
    alpha_over_spectral_norm: float | None = None
    alpha_weighted_two_qubit_count: float | None = None
    exact: bool = True
    error_bound: float | None = None
    builder_warnings: tuple[str, ...] = ()
    prior_art: str = ""

    @property
    def candidate_id(self) -> str:
        """Unique identifier for one measured method variant."""
        return self.method_id if not self.variant else f"{self.method_id}@{self.variant}"

    def to_dict(self) -> dict[str, object]:
        return {
            "method_id": self.method_id,
            "variant": self.variant,
            "candidate_id": self.candidate_id,
            "total_qubits": self.total_qubits,
            "ancilla_count": self.ancilla_count,
            "spectral_norm": self.spectral_norm,
            "alpha_over_spectral_norm": self.alpha_over_spectral_norm,
            "alpha_weighted_two_qubit_count": self.alpha_weighted_two_qubit_count,
            "exact": self.exact,
            "error_bound": self.error_bound,
            "builder_warnings": self.builder_warnings,
            "prior_art": self.prior_art,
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
            "canonical_parameters": _canonical_options_json(self.parameters),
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
                "transpiled_verification_tolerance": (
                    self.config.transpiled_verification_tolerance
                ),
                "max_dense_qubits": self.config.max_dense_qubits,
                "fable_compression_threshold": self.config.fable_compression_threshold,
                "matrix_analysis": asdict(self.config.matrix_analysis),
            },
            "assessments": [item.to_dict() for item in self.assessments],
            "benchmarks": [item.to_dict() for item in self.benchmarks],
            "library_versions": dict(self.library_versions),
        }


@dataclass(frozen=True)
class CandidateRequest:
    """One builder invocation; repeated method IDs allow explicit variants."""

    method_id: str
    options: Mapping[str, object] | tuple[tuple[str, object], ...] = ()
    name: str | None = None

    def __post_init__(self) -> None:
        if not self.method_id:
            raise ValueError("method_id must not be empty.")
        if isinstance(self.options, Mapping):
            options = tuple(sorted(self.options.items()))
        else:
            options = tuple(self.options)
        keys = [key for key, _ in options]
        if any(not isinstance(key, str) or not key for key in keys):
            raise ValueError("Candidate option names must be non-empty strings.")
        if len(set(keys)) != len(keys):
            raise ValueError("Candidate option names must be unique.")
        canonical_options = tuple(sorted(options))
        _canonical_options_json(canonical_options)
        object.__setattr__(self, "options", canonical_options)

    @property
    def canonical_options(self) -> str:
        return _canonical_options_json(self.options)


@dataclass(frozen=True)
class CandidateOutcome:
    """Result of running one requested candidate, including non-runnable cases."""

    request: CandidateRequest
    status: str
    assessment: Applicability | None
    benchmark: MethodBenchmark | None = None
    reason: str = ""
    error: str | None = None
    candidate_id: str | None = None


@dataclass(frozen=True)
class CandidateRun:
    """A generic builder campaign; only measured circuits enter ``benchmarks``."""

    matrix: np.ndarray
    config: ComparisonConfig
    outcomes: tuple[CandidateOutcome, ...]
    library_versions: tuple[tuple[str, str], ...]

    def __post_init__(self) -> None:
        matrix = np.array(self.matrix, dtype=np.complex128, copy=True)
        matrix.setflags(write=False)
        object.__setattr__(self, "matrix", matrix)

    @property
    def benchmarks(self) -> tuple[MethodBenchmark, ...]:
        return tuple(
            outcome.benchmark
            for outcome in self.outcomes
            if outcome.benchmark is not None
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "matrix_shape": list(self.matrix.shape),
            "config": {
                "benchmark": asdict(self.config.benchmark),
                "verification_tolerance": self.config.verification_tolerance,
                "transpiled_verification_tolerance": (
                    self.config.transpiled_verification_tolerance
                ),
                "max_dense_qubits": self.config.max_dense_qubits,
                "fable_compression_threshold": self.config.fable_compression_threshold,
                "matrix_analysis": asdict(self.config.matrix_analysis),
            },
            "outcomes": [
                {
                    "method_id": outcome.request.method_id,
                    "options": dict(outcome.request.options),
                    "canonical_options": outcome.request.canonical_options,
                    "status": outcome.status,
                    "candidate_id": outcome.candidate_id,
                    "reason": outcome.reason,
                    "error": outcome.error,
                    "assessment": (
                        None
                        if outcome.assessment is None
                        else {
                            "applicable": outcome.assessment.applicable,
                            "reason": outcome.assessment.reason,
                            "required_qubits": outcome.assessment.required_qubits,
                            "evidence": outcome.assessment.evidence,
                        }
                    ),
                    "benchmark": (
                        None if outcome.benchmark is None else outcome.benchmark.to_dict()
                    ),
                }
                for outcome in self.outcomes
            ],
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
    variant: str = "",
    exact: bool = True,
    error_bound: float | None = None,
    builder_warnings: tuple[str, ...] = (),
    prior_art: str = "",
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
    transpiled_verification_args = dict(verification_args)
    if config.transpiled_verification_tolerance is not None:
        transpiled_verification_args["tolerance"] = (
            config.transpiled_verification_tolerance
        )
    transpiled_verification = verify_block_encoding(
        transpiled_circuit, matrix, alpha, **transpiled_verification_args
    )
    transpiled_two_qubit_gates = _two_qubit_gate_count(transpiled_circuit)
    matrix_norm = spectral_norm(matrix)
    alpha_ratio = alpha_over_spectral_norm(float(alpha), matrix)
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
        transpiled_two_qubit_gate_count=transpiled_two_qubit_gates,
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
        variant=variant,
        total_qubits=int(circuit.num_qubits),
        ancilla_count=len(ancilla_qubits),
        spectral_norm=matrix_norm if math.isfinite(matrix_norm) else None,
        alpha_over_spectral_norm=alpha_ratio,
        alpha_weighted_two_qubit_count=(
            None if alpha_ratio is None else alpha_ratio * transpiled_two_qubit_gates
        ),
        exact=exact,
        error_bound=error_bound,
        builder_warnings=tuple(builder_warnings),
        prior_art=prior_art,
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
                parameters=(
                    ("cx_pruning", False),
                    ("encoding", "ry_rz"),
                    ("mode", "exact"),
                    ("rotation_tolerance", 0.0),
                    ("tolerance", 0.0),
                ),
                theoretical_error_bound=error_bound,
                builder_warnings=approximation.numerical_warnings,
                prior_art=get_builder(method_id).prior_art,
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
                exact=build.compression_threshold == 0.0,
                error_bound=None,
                builder_warnings=(
                    "FABLE block error is measured numerically; no rigorous "
                    "analytic bound is provided.",
                ),
                prior_art=get_builder(method_id).prior_art,
            )
        benchmarks.append(benchmark)

    return ComparisonRun(
        matrix=values,
        config=config,
        assessments=assessments,
        benchmarks=tuple(benchmarks),
        library_versions=_library_versions(),
    )


def _candidate_variant(
    encoding: BlockEncoding, request: CandidateRequest
) -> str:
    if request.options:
        identity_configuration = json.dumps(
            {
                "builder_variant": encoding.variant,
                "request_options": request.canonical_options,
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        digest = hashlib.sha256(
            identity_configuration.encode("utf-8")
        ).hexdigest()
        return f"options-sha256-{digest}"
    return encoding.variant


def run_candidates(
    matrix: ArrayLike,
    *,
    candidates: Iterable[CandidateRequest] | None = None,
    config: ComparisonConfig = ComparisonConfig(),
) -> CandidateRun:
    """Run registered builders independently, retaining errors and refusals.

    With no explicit requests, each registered builder is run once with its
    default options. A failed candidate does not prevent the remaining
    candidates from being measured.
    """
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError("Candidate comparison requires a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("Candidate comparison requires numeric matrix entries.")
    values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("Candidate comparison requires finite matrix entries.")

    requests = (
        tuple(candidates)
        if candidates is not None
        else tuple(CandidateRequest(builder.method_id) for builder in registered_builders())
    )
    outcomes: list[CandidateOutcome] = []
    seen_candidate_ids: set[str] = set()
    for request in requests:
        if not isinstance(request, CandidateRequest):
            raise TypeError("candidates must contain CandidateRequest instances.")
        try:
            builder: Builder = get_builder(request.method_id)
            assessment = builder.assess(values)
        except Exception as error:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=None,
                    error=f"{type(error).__name__}: {error}",
                )
            )
            continue
        if not isinstance(assessment, Applicability):
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=None,
                    error="Builder.assess must return an Applicability instance.",
                )
            )
            continue
        if not assessment.applicable:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="inapplicable",
                    assessment=assessment,
                    reason=assessment.reason,
                )
            )
            continue
        if (
            assessment.required_qubits is not None
            and assessment.required_qubits > config.max_dense_qubits
        ):
            reason = (
                f"Builder requires {assessment.required_qubits} qubits; dense "
                f"verification is limited to {config.max_dense_qubits}."
            )
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="inapplicable",
                    assessment=assessment,
                    reason=reason,
                )
            )
            continue

        construction_started = perf_counter()
        try:
            encoding = builder.build(values, **dict(request.options))
        except Exception as error:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=assessment,
                    error=f"{type(error).__name__}: {error}",
                )
            )
            continue
        construction_seconds = perf_counter() - construction_started
        if not isinstance(encoding, BlockEncoding):
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=assessment,
                    error="Builder.build must return a BlockEncoding instance.",
                )
            )
            continue
        if encoding.method_id != request.method_id:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=assessment,
                    error=(
                        f"Builder returned method_id {encoding.method_id!r}, "
                        f"expected {request.method_id!r}."
                    ),
                )
            )
            continue
        if encoding.num_qubits > config.max_dense_qubits:
            reason = (
                f"Builder produced {encoding.num_qubits} qubits; dense "
                f"verification is limited to {config.max_dense_qubits}."
            )
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="inapplicable",
                    assessment=assessment,
                    reason=reason,
                )
            )
            continue

        variant = _candidate_variant(encoding, request)
        candidate_id = (
            encoding.method_id if not variant else f"{encoding.method_id}@{variant}"
        )
        if candidate_id in seen_candidate_ids:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=assessment,
                    candidate_id=candidate_id,
                    error=f"Duplicate candidate identity {candidate_id!r}.",
                )
            )
            continue
        seen_candidate_ids.add(candidate_id)
        try:
            benchmark = _benchmark(
                encoding.method_id,
                request.name or builder.name,
                encoding.circuit,
                encoding.alpha,
                matrix=values,
                system_qubits=encoding.system_qubits,
                ancilla_qubits=encoding.ancilla_qubits,
                config=config,
                construction_seconds=construction_seconds,
                implementation_version=encoding.implementation_version,
                parameters=encoding.parameters,
                theoretical_error_bound=encoding.error_bound,
                variant=variant,
                exact=encoding.exact,
                error_bound=encoding.error_bound,
                builder_warnings=encoding.warnings,
                prior_art=encoding.prior_art,
            )
        except Exception as error:
            outcomes.append(
                CandidateOutcome(
                    request=request,
                    status="error",
                    assessment=assessment,
                    candidate_id=candidate_id,
                    error=f"{type(error).__name__}: {error}",
                )
            )
            continue
        outcomes.append(
            CandidateOutcome(
                request=request,
                status="completed",
                assessment=assessment,
                benchmark=benchmark,
                candidate_id=candidate_id,
            )
        )

    return CandidateRun(
        matrix=values,
        config=config,
        outcomes=tuple(outcomes),
        library_versions=_library_versions(),
    )


def _candidate_id(benchmark: object) -> str:
    candidate_id = getattr(benchmark, "candidate_id", None)
    if candidate_id is not None:
        return str(candidate_id)
    method_id = getattr(benchmark, "method_id", None)
    if method_id is None:
        raise AttributeError("Pareto candidates must expose candidate_id or method_id.")
    return str(method_id)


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
            if _candidate_id(other_benchmark) != _candidate_id(candidate)
        )
        if not dominated:
            front.append(candidate)
    return tuple(sorted(front, key=_candidate_id))


__all__ = [
    "ComparisonConfig",
    "ComparisonRun",
    "CandidateOutcome",
    "CandidateRequest",
    "CandidateRun",
    "MethodBenchmark",
    "pareto_front",
    "run_candidates",
    "run_method_comparison",
]
