"""Dense one-ancilla reference block encoding using an SVD.

This is a generic SVD-based construction, not an implementation of SIABLE's
recursive Block-ZXZ synthesis or diagonal-migration optimizations.
"""

from __future__ import annotations

import math
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, QuantumRegister
from qiskit.quantum_info import Operator
from qiskit.synthesis import OneQubitEulerDecomposer, qs_decomposition

from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.core import Applicability, BlockEncoding, register_builder
from qbed.verifier import VerificationReport, verify_block_encoding

_PRIOR_ART = (
    "Generic SVD/dilation construction; related optimized method: Li, Zhang and "
    "Zhang, SIABLE (2026), arXiv:2603.16492. This is not an implementation of SIABLE."
)
_MAX_DENSE_VERIFICATION_QUBITS = 9
_NUMERICAL_RANK_RELATIVE_THRESHOLD = 1e-13
_HADAMARD = np.array([[1.0, 1.0], [1.0, -1.0]], dtype=np.complex128) / math.sqrt(2.0)
_ONE_QUBIT = OneQubitEulerDecomposer(basis="U")
_ELEMENTARY_GATES = {"cx", "h", "rx", "ry", "rz", "u", "x"}


def _validated_square(matrix: ArrayLike) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError("The SVD dilation requires a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("The SVD dilation requires numeric matrix entries.")
    values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("The SVD dilation requires finite matrix entries.")
    return values


def synthesize_unitary_checked(
    unitary: np.ndarray, *, unitarity_tolerance: float = 1e-10
) -> tuple[QuantumCircuit, float]:
    """Synthesize a numerically unitary matrix and measure its spectral error."""
    if not math.isfinite(unitarity_tolerance) or unitarity_tolerance < 0.0:
        raise ValueError("unitarity_tolerance must be finite and non-negative.")
    values = np.asarray(unitary, dtype=np.complex128)
    if (
        values.ndim != 2
        or values.shape[0] != values.shape[1]
        or values.shape[0] < 1
        or values.shape[0] & (values.shape[0] - 1)
    ):
        raise ValueError("The unitary must have power-of-two square dimension >= 1.")
    if not np.all(np.isfinite(values)):
        raise ValueError("The unitary must have finite entries.")
    identity = np.eye(values.shape[0], dtype=np.complex128)
    unitarity_error = float(np.linalg.norm(values.conj().T @ values - identity, ord=2))
    if unitarity_error > unitarity_tolerance:
        raise ValueError(
            "Input is not unitary within "
            f"{unitarity_tolerance:g} (error {unitarity_error:.6g})."
        )
    num_qubits = values.shape[0].bit_length() - 1
    if num_qubits == 0:
        circuit = QuantumCircuit(global_phase=float(np.angle(values[0, 0])))
    else:
        circuit = _ONE_QUBIT(values) if num_qubits == 1 else qs_decomposition(values)
    if set(circuit.count_ops()).difference(_ELEMENTARY_GATES):
        raise RuntimeError("Qiskit synthesis returned a non-elementary instruction.")
    synthesis_error = float(np.linalg.norm(Operator(circuit).data - values, ord=2))
    return circuit, synthesis_error


def _single_system_qubit_circuit(
    left: np.ndarray, singular: np.ndarray, right_h: np.ndarray, alpha: float
) -> tuple[QuantumCircuit, float]:
    """Use one ancilla-controlled CX for any matrix padded to dimension two."""
    first, second = np.arccos(np.clip(singular / alpha, 0.0, 1.0))
    before, before_error = synthesize_unitary_checked(_HADAMARD @ right_h)
    after, after_error = synthesize_unitary_checked(left @ _HADAMARD)
    system = QuantumRegister(1, "system")
    ancilla = QuantumRegister(1, "ancilla")
    circuit = QuantumCircuit(system, ancilla)
    circuit.compose(before, qubits=[system[0]], inplace=True)
    circuit.ry(float(first - second), ancilla[0])
    circuit.cx(ancilla[0], system[0])
    circuit.ry(float(first + second), ancilla[0])
    circuit.compose(after, qubits=[system[0]], inplace=True)
    return circuit, max(before_error, after_error)


def _verify_candidate(
    circuit: QuantumCircuit,
    values: np.ndarray,
    alpha: float,
    num_system_qubits: int,
    tolerance: float,
) -> VerificationReport:
    return verify_block_encoding(
        circuit,
        values,
        alpha,
        system_qubits=tuple(range(num_system_qubits)),
        ancilla_qubits=(num_system_qubits,),
        tolerance=tolerance * max(1.0, alpha),
        max_dense_qubits=_MAX_DENSE_VERIFICATION_QUBITS,
    )


def _verification_passed(report: VerificationReport, tolerance: float) -> bool:
    return (
        report.status == "verified_within_tolerance"
        and report.unitarity_error is not None
        and report.unitarity_error <= tolerance
    )


def build_svd_dilation_block_encoding(
    matrix: ArrayLike,
    *,
    seed: int = 0,
    synthesis_tolerance: float = 1e-10,
    max_synthesis_attempts: int = 4,
) -> BlockEncoding:
    """Build an SVD-based reference with one ancilla and ``alpha=||A||_2``.

    No singular value is truncated or treated as zero. Unitary-synthesis errors
    are measured and checked against ``synthesis_tolerance``; since these
    measurements are not rigorous analytic bounds, the returned
    ``BlockEncoding.error_bound`` is ``None``. The complete circuit is also
    independently verified before it is returned.
    """
    if not isinstance(seed, (int, np.integer)) or isinstance(seed, (bool, np.bool_)):
        raise TypeError("seed must be an integer.")
    if not math.isfinite(synthesis_tolerance) or synthesis_tolerance < 0.0:
        raise ValueError("synthesis_tolerance must be finite and non-negative.")
    if (
        not isinstance(max_synthesis_attempts, (int, np.integer))
        or isinstance(max_synthesis_attempts, (bool, np.bool_))
        or max_synthesis_attempts < 1
    ):
        raise ValueError("max_synthesis_attempts must be a positive integer.")

    started = perf_counter()
    values = _validated_square(matrix)
    dimension = int(values.shape[0])
    num_system = max(1, (dimension - 1).bit_length())
    if num_system + 1 > _MAX_DENSE_VERIFICATION_QUBITS:
        raise ValueError(
            "The SVD reference is limited to "
            f"{_MAX_DENSE_VERIFICATION_QUBITS - 1} system qubits for dense "
            "complete-circuit verification."
        )
    padded_dimension = 1 << num_system
    padded = np.zeros((padded_dimension, padded_dimension), dtype=np.complex128)
    padded[:dimension, :dimension] = values
    scale = float(np.max(np.abs(padded)))

    if scale == 0.0:
        left = np.eye(padded_dimension, dtype=np.complex128)
        singular = np.zeros(padded_dimension, dtype=np.float64)
        right_h = left.copy()
        alpha = 1.0
        rank = 0
    else:
        left, scaled_singular, right_h = np.linalg.svd(padded / scale)
        with np.errstate(over="ignore", invalid="ignore"):
            singular = scaled_singular * scale
        alpha = float(singular[0])
        if not math.isfinite(alpha):
            raise ValueError("The spectral norm overflows float64.")
        rank = int(
            np.count_nonzero(
                singular > _NUMERICAL_RANK_RELATIVE_THRESHOLD * alpha
            )
        )

    attempts = 0
    synthesis_errors: list[float] = []
    full_block_error: float | None = None
    circuit: QuantumCircuit | None = None
    variant = ""
    last_block_error: float | None = None

    if scale == 0.0:
        system = QuantumRegister(num_system, "system")
        ancilla = QuantumRegister(1, "ancilla")
        circuit = QuantumCircuit(system, ancilla)
        circuit.x(ancilla[0])
        variant = "zero"
    elif num_system == 1:
        candidate, synthesis_error = _single_system_qubit_circuit(
            left, singular, right_h, alpha
        )
        attempts = 1
        synthesis_errors.append(synthesis_error)
        if synthesis_error <= synthesis_tolerance:
            report = _verify_candidate(
                candidate, values, alpha, num_system, synthesis_tolerance
            )
            if _verification_passed(report, synthesis_tolerance):
                circuit = candidate
                full_block_error = report.block_error
                variant = "one_cx"
            else:
                last_block_error = report.block_error

    if circuit is None and scale != 0.0:
        rng = np.random.default_rng(int(seed))
        right = right_h.conj().T
        for attempt in range(int(max_synthesis_attempts)):
            left_try, right_try = left.copy(), right.copy()
            if attempt:
                phases = np.exp(2j * np.pi * rng.random(padded_dimension))
                left_try = left_try * phases
                right_try = right_try * phases
            left_circuit, left_error = synthesize_unitary_checked(left_try)
            right_circuit, right_error = synthesize_unitary_checked(right_try.conj().T)
            attempts += 1
            synthesis_error = max(left_error, right_error)
            synthesis_errors.append(synthesis_error)
            if synthesis_error > synthesis_tolerance:
                continue

            core, core_alpha = build_diagonal_block_encoding(
                np.diag(singular / alpha),
                encoding="signed_ry",
                cx_pruning=True,
            )
            if core_alpha != 1.0:
                raise RuntimeError("The normalized singular-value core must have alpha 1.")
            system = QuantumRegister(num_system, "system")
            ancilla = QuantumRegister(1, "ancilla")
            candidate = QuantumCircuit(system, ancilla)
            candidate.compose(right_circuit, qubits=list(system), inplace=True)
            candidate.compose(core, qubits=[*system, ancilla[0]], inplace=True)
            candidate.compose(left_circuit, qubits=list(system), inplace=True)
            report = _verify_candidate(
                candidate, values, alpha, num_system, synthesis_tolerance
            )
            last_block_error = report.block_error
            if _verification_passed(report, synthesis_tolerance):
                circuit = candidate
                full_block_error = report.block_error
                break
        if circuit is None:
            raise RuntimeError(
                "SVD dilation failed its subcircuit or complete-block verification "
                f"at tolerance {synthesis_tolerance:g}; synthesis errors "
                f"{synthesis_errors}, last block error {last_block_error}."
            )

    if circuit is None:
        raise RuntimeError("No SVD circuit passed complete-block verification.")
    if full_block_error is None:
        report = _verify_candidate(circuit, values, alpha, num_system, synthesis_tolerance)
        if not _verification_passed(report, synthesis_tolerance):
            raise RuntimeError(
                "The zero-matrix circuit failed complete-block verification: "
                f"block error {report.block_error}, unitarity error "
                f"{report.unitarity_error}."
            )
        full_block_error = report.block_error

    variant_parts = [variant] if variant else []
    if variant not in ("zero",) and int(seed) != 0:
        variant_parts.append(f"seed={int(seed)}")
    if float(synthesis_tolerance) != 1e-10:
        variant_parts.append(f"synthesis_tolerance={float(synthesis_tolerance):g}")
    if variant not in ("zero",) and int(max_synthesis_attempts) != 4:
        variant_parts.append(f"max_synthesis_attempts={int(max_synthesis_attempts)}")
    variant = ",".join(variant_parts)

    return BlockEncoding(
        circuit=circuit,
        alpha=alpha,
        system_qubits=tuple(range(num_system)),
        ancilla_qubits=(num_system,),
        method_id="svd_dilation",
        variant=variant,
        input_shape=(dimension, dimension),
        exact=True,
        error_bound=None,
        parameters=(
            ("full_block_error", full_block_error),
            ("max_synthesis_attempts", int(max_synthesis_attempts)),
            ("max_synthesis_error", max(synthesis_errors, default=0.0)),
            ("numerical_rank", rank),
            (
                "numerical_rank_relative_threshold",
                _NUMERICAL_RANK_RELATIVE_THRESHOLD,
            ),
            ("seed", int(seed)),
            ("synthesis_attempts", attempts),
            ("synthesis_tolerance", float(synthesis_tolerance)),
            (
                "block_verification_tolerance",
                float(synthesis_tolerance) * max(1.0, alpha),
            ),
        ),
        warnings=(
            "Synthesis errors are numerically measured, not rigorous analytic bounds.",
            "Reported numerical rank is diagnostic only; singular values are retained.",
        ),
        construction_seconds=perf_counter() - started,
        prior_art=_PRIOR_ART,
    )


class SvdDilationBuilder:
    """Generic dense SVD reference builder."""

    method_id = "svd_dilation"
    name = "SVD dilation"
    prior_art = _PRIOR_ART

    def assess(self, matrix: np.ndarray) -> Applicability:
        try:
            values = _validated_square(matrix)
        except (TypeError, ValueError) as error:
            return Applicability(False, str(error))
        num_system = max(1, (int(values.shape[0]) - 1).bit_length())
        return Applicability(
            True,
            "Any finite square matrix (dense SVD reference).",
            required_qubits=num_system + 1,
        )

    def build(self, matrix: np.ndarray, **options: object) -> BlockEncoding:
        return build_svd_dilation_block_encoding(matrix, **options)


register_builder(SvdDilationBuilder())

__all__ = [
    "SvdDilationBuilder",
    "build_svd_dilation_block_encoding",
    "synthesize_unitary_checked",
]
