"""Numerically checked unitary transformations of existing block encodings."""

from __future__ import annotations

from dataclasses import dataclass
import math
from time import perf_counter
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike
from qiskit.quantum_info import Operator

from qbed.builders.svd_dilation import synthesize_unitary_checked
from qbed.core import BlockEncoding
from qbed.verifier import VerificationReport, verify_block_encoding

_MAX_DENSE_VERIFICATION_QUBITS = 9
_VERIFICATION_STATUS = Literal["verified_within_tolerance", "failed"]
_BOUND_STATUS = Literal["conditional_not_certified", "unavailable"]
_EPSILON_SOURCE = Literal["source_error_bound", "measured_numeric_estimate"]


@dataclass(frozen=True)
class ErrorPropagationBound:
    """A conditional normalized bound and its comparison with simulation.

    ``value_alpha_normalized`` is dimensionless. A computed value is
    conditional on ``assumptions`` and is not a formally certified floating-
    point upper bound. An unavailable value always includes a reason.
    """

    value_alpha_normalized: float | None
    status: _BOUND_STATUS
    assumptions: tuple[str, ...]
    unavailable_reason: str | None
    measured_error_covered: bool | None


@dataclass(frozen=True)
class UnitaryTransformDiagnostics:
    """Measured errors and conditional E8.2 propagation calculations.

    All fields ending in ``_abs`` are spectral-norm errors in matrix units.
    The corresponding ``_alpha_normalized`` fields are obtained by dividing
    by the unchanged block-encoding normalization ``alpha``. Residuals,
    norms, and synthesis/composition errors are numerical measurements.
    ``ErrorPropagationBound`` values are conditional theoretical formulas,
    not certified upper bounds.
    """

    source_encoding_error_abs: float
    source_encoding_error_alpha_normalized: float
    source_error_bound: float | None
    source_error_bound_alpha_normalized: float | None
    epsilon_prime_used_for_bounds_alpha_normalized: float
    epsilon_prime_source: _EPSILON_SOURCE
    source_block_norm_b: float
    target_matrix_spectral_norm: float
    target_norm_alpha_kappa: float
    matrix_relation_error_abs: float
    relation_residual_alpha_normalized: float
    left_unitarity_residual: float
    right_unitarity_residual: float
    left_synthesis_error_abs: float
    right_synthesis_error_abs: float
    final_block_error_abs: float
    final_block_error_alpha_normalized: float
    composition_error_abs: float
    composition_error_alpha_normalized: float
    cross_bound_left: ErrorPropagationBound
    cross_bound_right: ErrorPropagationBound
    best_cross_bound: ErrorPropagationBound
    simplified_bound: ErrorPropagationBound
    global_phase_ignored: bool = False

    @property
    def epsilon_prime_measured_alpha_normalized(self) -> float:
        """Measured ``||B - A'_pad/alpha||_2`` from the source verification."""
        return self.source_encoding_error_alpha_normalized


@dataclass(frozen=True)
class UnitaryTransformResult:
    """The transformed encoding and independent source/final verification."""

    encoding: BlockEncoding
    source_verification: VerificationReport
    final_verification: VerificationReport
    diagnostics: UnitaryTransformDiagnostics
    status: _VERIFICATION_STATUS


def _validated_matrix(matrix: ArrayLike, name: str) -> np.ndarray:
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.shape[0] == 0 or raw.shape[0] != raw.shape[1]:
        raise ValueError(f"{name} must be a non-empty square matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError(f"{name} must contain real or complex numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{name} must contain finite values representable as complex128.")
    return values


def _validate_tolerance(name: str, value: float) -> float:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and non-negative.")
    return float(value)


def _extend_by_identity(matrix: np.ndarray, dimension: int) -> np.ndarray:
    extended = np.eye(dimension, dtype=np.complex128)
    extended[: matrix.shape[0], : matrix.shape[1]] = matrix
    return extended


def transform_block_encoding(
    encoding: BlockEncoding,
    source_matrix: ArrayLike,
    target_matrix: ArrayLike,
    left: ArrayLike,
    right: ArrayLike,
    *,
    unitarity_tolerance: float = 1e-10,
    relation_tolerance: float = 1e-10,
    synthesis_tolerance: float = 1e-10,
    verification_tolerance: float = 1e-10,
    max_dense_qubits: int = _MAX_DENSE_VERIFICATION_QUBITS,
) -> UnitaryTransformResult:
    """Apply ``R†``, the source encoding, then ``L`` to its system register.

    The required matrix relation is ``source_matrix = L† target_matrix R``.
    For a logical matrix dimension ``m`` smaller than the system dimension
    ``D``, ``L`` and ``R`` are extended as ``L ⊕ I_(D-m)`` and
    ``R ⊕ I_(D-m)``. This preserves the verifier's zero-padded matrix
    embedding. Unitarity, synthesis, and block checks are numerical; this
    function never claims a proof of exact unitarity or exact construction.
    Conditional E8.2 propagation bounds include the measured normalized
    matrix-relation residual. They are not formally certified bounds.

    ``relation_tolerance`` is an absolute spectral-norm tolerance. Source and
    final verification errors are reported both in absolute matrix units and
    normalized by ``alpha``. Global phase is retained in every comparison.
    """
    started = perf_counter()
    if not isinstance(encoding, BlockEncoding):
        raise TypeError("encoding must be a BlockEncoding.")
    unitarity_tolerance = _validate_tolerance(
        "unitarity_tolerance", unitarity_tolerance
    )
    relation_tolerance = _validate_tolerance(
        "relation_tolerance", relation_tolerance
    )
    synthesis_tolerance = _validate_tolerance(
        "synthesis_tolerance", synthesis_tolerance
    )
    verification_tolerance = _validate_tolerance(
        "verification_tolerance", verification_tolerance
    )
    if (
        not isinstance(max_dense_qubits, (int, np.integer))
        or isinstance(max_dense_qubits, (bool, np.bool_))
        or max_dense_qubits < 1
    ):
        raise ValueError("max_dense_qubits must be a positive integer.")

    source = _validated_matrix(source_matrix, "source_matrix")
    target = _validated_matrix(target_matrix, "target_matrix")
    left_values = _validated_matrix(left, "left")
    right_values = _validated_matrix(right, "right")
    logical_dimension = int(source.shape[0])
    expected_shape = (logical_dimension, logical_dimension)
    for name, values in (
        ("target_matrix", target),
        ("left", left_values),
        ("right", right_values),
    ):
        if values.shape != expected_shape:
            raise ValueError(
                f"{name} has shape {values.shape}; expected {expected_shape}."
            )
    if encoding.input_shape != expected_shape:
        raise ValueError(
            "encoding.input_shape must match source_matrix; "
            f"got {encoding.input_shape}, expected {expected_shape}."
        )
    if getattr(encoding.circuit, "layout", None) is not None:
        raise ValueError(
            "E8.1 requires an untranspiled source circuit without a Qiskit layout."
        )
    if encoding.circuit.num_clbits:
        raise ValueError("E8.1 requires a circuit without classical bits.")

    system_dimension = 1 << len(encoding.system_qubits)
    if logical_dimension > system_dimension:
        raise ValueError(
            "source_matrix does not fit in the encoding's logical system register."
        )
    if encoding.circuit.num_qubits > max_dense_qubits:
        raise ValueError(
            f"E8.1 dense verification is limited to {max_dense_qubits} qubits; "
            f"the source circuit has {encoding.circuit.num_qubits}."
        )

    identity = np.eye(logical_dimension, dtype=np.complex128)
    left_unitarity_residual = float(
        np.linalg.norm(left_values.conj().T @ left_values - identity, ord=2)
    )
    right_unitarity_residual = float(
        np.linalg.norm(right_values.conj().T @ right_values - identity, ord=2)
    )
    if left_unitarity_residual > unitarity_tolerance:
        raise ValueError(
            "left is not unitary within "
            f"{unitarity_tolerance:g} (residual {left_unitarity_residual:.6g})."
        )
    if right_unitarity_residual > unitarity_tolerance:
        raise ValueError(
            "right is not unitary within "
            f"{unitarity_tolerance:g} (residual {right_unitarity_residual:.6g})."
        )

    expected_source = left_values.conj().T @ target @ right_values
    relation_error = float(np.linalg.norm(source - expected_source, ord=2))
    if relation_error > relation_tolerance:
        raise ValueError(
            "source_matrix != left.conj().T @ target_matrix @ right within "
            f"{relation_tolerance:g} (absolute spectral error {relation_error:.6g})."
        )

    source_verification = verify_block_encoding(
        encoding.circuit,
        source,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=encoding.error_bound,
        max_dense_qubits=max_dense_qubits,
    )
    if source_verification.status == "impossible" or source_verification.block is None:
        raise RuntimeError(
            "The source block could not be independently verified: "
            + "; ".join(source_verification.warnings)
        )

    left_extended = _extend_by_identity(left_values, system_dimension)
    right_extended = _extend_by_identity(right_values, system_dimension)
    left_circuit, left_synthesis_error = synthesize_unitary_checked(
        left_extended, unitarity_tolerance=unitarity_tolerance
    )
    right_circuit, right_synthesis_error = synthesize_unitary_checked(
        right_extended, unitarity_tolerance=unitarity_tolerance
    )
    if left_synthesis_error > synthesis_tolerance:
        raise RuntimeError(
            "left synthesis error exceeds synthesis_tolerance: "
            f"{left_synthesis_error:.6g} > {synthesis_tolerance:g}."
        )
    if right_synthesis_error > synthesis_tolerance:
        raise RuntimeError(
            "right synthesis error exceeds synthesis_tolerance: "
            f"{right_synthesis_error:.6g} > {synthesis_tolerance:g}."
        )

    transformed_circuit = encoding.circuit.copy_empty_like()
    transformed_circuit.global_phase = 0.0
    transformed_circuit.compose(
        right_circuit.inverse(),
        qubits=list(encoding.system_qubits),
        inplace=True,
    )
    transformed_circuit.compose(
        encoding.circuit,
        qubits=list(transformed_circuit.qubits),
        inplace=True,
    )
    transformed_circuit.compose(
        left_circuit,
        qubits=list(encoding.system_qubits),
        inplace=True,
    )

    final_verification = verify_block_encoding(
        transformed_circuit,
        target,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        tolerance=verification_tolerance,
        theoretical_error_bound=None,
        max_dense_qubits=max_dense_qubits,
    )
    if final_verification.status == "impossible" or final_verification.block is None:
        raise RuntimeError(
            "The transformed block could not be independently verified: "
            + "; ".join(final_verification.warnings)
        )

    left_operator = Operator(left_circuit).data
    right_operator = Operator(right_circuit).data
    source_reconstructed = encoding.alpha * source_verification.block
    final_reconstructed = encoding.alpha * final_verification.block
    composition_error = float(
        np.linalg.norm(
            final_reconstructed
            - left_operator @ source_reconstructed @ right_operator.conj().T,
            ord=2,
        )
    )
    source_error_abs = float(source_verification.block_error)
    source_error_alpha_normalized = source_error_abs / encoding.alpha
    final_error_abs = float(final_verification.block_error)
    final_error_alpha_normalized = final_error_abs / encoding.alpha
    source_error_bound_alpha_normalized = (
        encoding.error_bound / encoding.alpha
        if encoding.error_bound is not None
        else None
    )
    if source_error_bound_alpha_normalized is None:
        epsilon_for_bounds = source_error_alpha_normalized
        epsilon_source: _EPSILON_SOURCE = "measured_numeric_estimate"
    else:
        epsilon_for_bounds = source_error_bound_alpha_normalized
        epsilon_source = "source_error_bound"
    source_block_norm = float(np.linalg.norm(source_verification.block, ord=2))
    target_norm = float(np.linalg.norm(target, ord=2))
    target_norm_alpha = target_norm / encoding.alpha
    relation_residual = relation_error / encoding.alpha
    measured_final_error = final_error_alpha_normalized
    comparison_tolerance = verification_tolerance / encoding.alpha

    bound_assumptions = (
        "L and R are assumed mathematically unitary; passing the numerical "
        "residual tolerance does not prove exact unitarity.",
        "The source circuit passes the numerical unitarity check.",
        "Synthesized circuits are unitary in the ideal Qiskit gate model; "
        "their deltas are measured, not certified upper bounds.",
        "The measured normalized matrix-relation residual rho is added to "
        "each propagation formula.",
        "All norms are floating-point measurements and are not "
        "outward-rounded certified bounds.",
    )
    source_unitary_verified = (
        source_verification.unitarity_error is not None
        and source_verification.unitarity_error <= verification_tolerance
    )
    if source_unitary_verified:
        common_term = epsilon_for_bounds + relation_residual
        cross_left_value = (
            common_term
            + source_block_norm * left_synthesis_error
            + target_norm_alpha * right_synthesis_error
        )
        cross_right_value = (
            common_term
            + target_norm_alpha * left_synthesis_error
            + source_block_norm * right_synthesis_error
        )

        def available_bound(
            value: float, assumptions: tuple[str, ...] = bound_assumptions
        ) -> ErrorPropagationBound:
            return ErrorPropagationBound(
                value_alpha_normalized=value,
                status="conditional_not_certified",
                assumptions=assumptions,
                unavailable_reason=None,
                measured_error_covered=(
                    measured_final_error <= value + comparison_tolerance
                ),
            )

        cross_bound_left = available_bound(cross_left_value)
        cross_bound_right = available_bound(cross_right_value)
        best_cross_bound = available_bound(
            min(cross_left_value, cross_right_value)
        )
        if source_block_norm <= 1.0 and target_norm_alpha <= 1.0:
            simplified_bound = available_bound(
                common_term + left_synthesis_error + right_synthesis_error,
                assumptions=(
                    *bound_assumptions,
                    "The measured source_block_norm_b and target_norm_alpha_kappa "
                    "are both <= 1.",
                ),
            )
        else:
            simplified_bound = ErrorPropagationBound(
                value_alpha_normalized=None,
                status="unavailable",
                assumptions=bound_assumptions,
                unavailable_reason=(
                    "The simplified bound requires source_block_norm_b <= 1 "
                    "and target_norm_alpha_kappa <= 1."
                ),
                measured_error_covered=None,
            )
    else:
        unavailable_reason = (
            "The source circuit did not pass the numerical unitarity check; "
            "the propagation formulas' unitary-source hypothesis is not met."
        )
        unavailable_bound = ErrorPropagationBound(
            value_alpha_normalized=None,
            status="unavailable",
            assumptions=bound_assumptions,
            unavailable_reason=unavailable_reason,
            measured_error_covered=None,
        )
        cross_bound_left = unavailable_bound
        cross_bound_right = unavailable_bound
        best_cross_bound = unavailable_bound
        simplified_bound = unavailable_bound

    diagnostics = UnitaryTransformDiagnostics(
        source_encoding_error_abs=source_error_abs,
        source_encoding_error_alpha_normalized=source_error_alpha_normalized,
        source_error_bound=encoding.error_bound,
        source_error_bound_alpha_normalized=source_error_bound_alpha_normalized,
        epsilon_prime_used_for_bounds_alpha_normalized=epsilon_for_bounds,
        epsilon_prime_source=epsilon_source,
        source_block_norm_b=source_block_norm,
        target_matrix_spectral_norm=target_norm,
        target_norm_alpha_kappa=target_norm_alpha,
        matrix_relation_error_abs=relation_error,
        relation_residual_alpha_normalized=relation_residual,
        left_unitarity_residual=left_unitarity_residual,
        right_unitarity_residual=right_unitarity_residual,
        left_synthesis_error_abs=left_synthesis_error,
        right_synthesis_error_abs=right_synthesis_error,
        final_block_error_abs=final_error_abs,
        final_block_error_alpha_normalized=final_error_alpha_normalized,
        composition_error_abs=composition_error,
        composition_error_alpha_normalized=composition_error / encoding.alpha,
        cross_bound_left=cross_bound_left,
        cross_bound_right=cross_bound_right,
        best_cross_bound=best_cross_bound,
        simplified_bound=simplified_bound,
        global_phase_ignored=False,
    )
    propagation_bound_violated = any(
        bound.measured_error_covered is False
        for bound in (
            cross_bound_left,
            cross_bound_right,
            simplified_bound,
        )
    )
    status: _VERIFICATION_STATUS = (
        "verified_within_tolerance"
        if source_verification.status == "verified_within_tolerance"
        and final_verification.status == "verified_within_tolerance"
        and composition_error <= verification_tolerance
        and not propagation_bound_violated
        else "failed"
    )

    warnings = [
        *encoding.warnings,
        "E8.2 propagation values are conditional and not formally certified; "
        "the output has no theoretical error_bound.",
    ]
    if best_cross_bound.status == "unavailable":
        warnings.append(best_cross_bound.unavailable_reason or "Propagation bounds unavailable.")
    if (
        simplified_bound.status == "unavailable"
        and best_cross_bound.status != "unavailable"
    ):
        warnings.append(
            simplified_bound.unavailable_reason
            or "The simplified propagation bound is unavailable."
        )
    if propagation_bound_violated:
        warnings.append(
            "Measured final normalized error exceeds at least one applicable "
            "conditional propagation bound."
        )
    transformed_encoding = BlockEncoding(
        circuit=transformed_circuit,
        alpha=encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        method_id="unitary_transform",
        variant=f"from_{encoding.candidate_id}",
        input_shape=expected_shape,
        exact=False,
        error_bound=None,
        parameters=(
            ("source_candidate_id", encoding.candidate_id),
            ("source_exact", encoding.exact),
            ("source_error_bound", encoding.error_bound),
            ("best_cross_bound_alpha_normalized", best_cross_bound.value_alpha_normalized),
            ("simplified_bound_alpha_normalized", simplified_bound.value_alpha_normalized),
            ("unitarity_tolerance", unitarity_tolerance),
            ("relation_tolerance", relation_tolerance),
            ("synthesis_tolerance", synthesis_tolerance),
            ("verification_tolerance", verification_tolerance),
        ),
        warnings=tuple(warnings),
        construction_seconds=perf_counter() - started,
        implementation_version="QBED E8.2",
        prior_art=encoding.prior_art,
    )
    return UnitaryTransformResult(
        encoding=transformed_encoding,
        source_verification=source_verification,
        final_verification=final_verification,
        diagnostics=diagnostics,
        status=status,
    )


__all__ = [
    "ErrorPropagationBound",
    "UnitaryTransformDiagnostics",
    "UnitaryTransformResult",
    "transform_block_encoding",
]
