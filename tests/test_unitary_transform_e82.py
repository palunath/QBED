from dataclasses import replace

import numpy as np
import pytest
from qiskit import QuantumCircuit

import qbed.builders.unitary_transform as unitary_transform
from qbed.builders import (
    build_svd_dilation_block_encoding,
    transform_block_encoding,
)
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.core import BlockEncoding
from qbed.verifier import block_error_bound, verify_block_encoding


def _source(matrix, *, alpha=None, error_bound=None, exact=True):
    base = build_svd_dilation_block_encoding(matrix)
    return BlockEncoding(
        circuit=base.circuit,
        alpha=base.alpha if alpha is None else alpha,
        system_qubits=base.system_qubits,
        ancilla_qubits=base.ancilla_qubits,
        method_id="e82_source",
        input_shape=matrix.shape,
        exact=exact,
        error_bound=error_bound,
    )


def _target_for_relation(source, left, right):
    return np.linalg.solve(left.conj().T, source) @ np.linalg.inv(right)


def _run(source_matrix, left, right, *, target=None, **options):
    source = _source(source_matrix)
    if target is None:
        target = _target_for_relation(source_matrix, left, right)
    return source, target, transform_block_encoding(
        source, source_matrix, target, left, right, **options
    )


def _approximate_unity(value):
    return np.diag([1.0 + value, 1.0]).astype(np.complex128)


def test_exact_synthesis_and_both_cross_bounds_match_their_formulas():
    matrix = np.array([[0.2, 0.1j], [0.0, -0.15]], dtype=np.complex128)
    left = np.eye(2, dtype=np.complex128)
    right = np.eye(2, dtype=np.complex128)

    _, _, result = _run(matrix, left, right)
    diagnostics = result.diagnostics
    epsilon = diagnostics.epsilon_prime_used_for_bounds_alpha_normalized
    rho = diagnostics.relation_residual_alpha_normalized
    b = diagnostics.source_block_norm_b
    kappa = diagnostics.target_norm_alpha_kappa
    delta_left = diagnostics.left_synthesis_error_abs
    delta_right = diagnostics.right_synthesis_error_abs

    expected_left = epsilon + b * delta_left + kappa * delta_right + rho
    expected_right = epsilon + kappa * delta_left + b * delta_right + rho
    assert result.status == "verified_within_tolerance"
    assert delta_left == pytest.approx(0.0, abs=1e-14)
    assert delta_right == pytest.approx(0.0, abs=1e-14)
    assert diagnostics.cross_bound_left.value_alpha_normalized == pytest.approx(
        expected_left
    )
    assert diagnostics.cross_bound_right.value_alpha_normalized == pytest.approx(
        expected_right
    )
    assert diagnostics.best_cross_bound.value_alpha_normalized == pytest.approx(
        min(expected_left, expected_right)
    )
    assert diagnostics.best_cross_bound.status == "conditional_not_certified"
    assert diagnostics.best_cross_bound.measured_error_covered is True


@pytest.mark.parametrize(
    ("left_delta", "right_delta", "expected_side"),
    [
        (1e-8, 0.0, "left"),
        (0.0, 1e-8, "right"),
        (1e-8, 1e-8, "both"),
    ],
)
def test_approximate_synthesis_errors_propagate_from_each_side(
    left_delta, right_delta, expected_side
):
    source_matrix = np.array(
        [[0.2 + 0.05j, 0.03], [-0.04j, -0.1 + 0.02j]],
        dtype=np.complex128,
    )
    left = _approximate_unity(left_delta) if left_delta else np.eye(2)
    right = _approximate_unity(right_delta) if right_delta else np.eye(2)

    _, _, result = _run(
        source_matrix,
        left,
        right,
        unitarity_tolerance=1e-6,
        relation_tolerance=1e-9,
        synthesis_tolerance=1e-6,
        verification_tolerance=1e-6,
    )

    assert result.status == "verified_within_tolerance"
    if expected_side in ("left", "both"):
        assert result.diagnostics.left_synthesis_error_abs > 0.0
    else:
        assert result.diagnostics.left_synthesis_error_abs < 1e-14
    if expected_side in ("right", "both"):
        assert result.diagnostics.right_synthesis_error_abs > 0.0
    else:
        assert result.diagnostics.right_synthesis_error_abs < 1e-14
    assert result.diagnostics.best_cross_bound.measured_error_covered is True


def test_simplified_bound_is_reported_only_when_b_and_kappa_are_contractions():
    matrix = np.array([[0.2, 0.0], [0.0, -0.1]], dtype=np.complex128)
    _, _, result = _run(matrix, np.eye(2), np.eye(2))
    diagnostics = result.diagnostics

    if (
        diagnostics.source_block_norm_b <= 1.0
        and diagnostics.target_norm_alpha_kappa <= 1.0
    ):
        expected = (
            diagnostics.epsilon_prime_used_for_bounds_alpha_normalized
            + diagnostics.left_synthesis_error_abs
            + diagnostics.right_synthesis_error_abs
            + diagnostics.relation_residual_alpha_normalized
        )
        assert diagnostics.simplified_bound.value_alpha_normalized == pytest.approx(
            expected
        )
        assert diagnostics.simplified_bound.measured_error_covered is True
    else:
        assert diagnostics.simplified_bound.status == "unavailable"
        assert diagnostics.simplified_bound.unavailable_reason is not None


def test_source_approximation_uses_its_theoretical_bound_not_a_measured_error():
    matrix = np.diag([1.0, 1.0 - 1e-12]).astype(np.complex128)
    circuit, alpha, approximation = build_diagonal_block_encoding(
        matrix,
        mode="approximate",
        rotation_tolerance=0.01,
        return_report=True,
    )
    source_bound = block_error_bound(alpha, approximation)
    source = BlockEncoding(
        circuit=circuit,
        alpha=alpha,
        system_qubits=(0,),
        ancilla_qubits=(1,),
        method_id="approximate_diagonal_source",
        input_shape=matrix.shape,
        exact=False,
        error_bound=source_bound,
    )

    result = transform_block_encoding(
        source,
        matrix,
        matrix,
        np.eye(2),
        np.eye(2),
        verification_tolerance=0.02,
    )

    assert source_bound > 0.0
    assert result.diagnostics.source_encoding_error_abs > 0.0
    assert result.diagnostics.source_error_bound == source_bound
    assert result.diagnostics.epsilon_prime_source == "source_error_bound"
    assert result.diagnostics.epsilon_prime_used_for_bounds_alpha_normalized == (
        source_bound / alpha
    )
    assert result.encoding.error_bound is None
    assert result.encoding.exact is False


def test_relation_residual_rho_is_added_to_both_cross_bounds():
    matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    target = matrix.copy()
    target[0, 0] += 2e-11
    source = _source(matrix)

    result = transform_block_encoding(
        source,
        matrix,
        target,
        np.eye(2),
        np.eye(2),
        relation_tolerance=1e-9,
        verification_tolerance=1e-9,
    )
    diagnostics = result.diagnostics
    rho = diagnostics.matrix_relation_error_abs / source.alpha

    assert diagnostics.relation_residual_alpha_normalized == pytest.approx(rho)
    assert diagnostics.cross_bound_left.value_alpha_normalized is not None
    assert diagnostics.cross_bound_right.value_alpha_normalized is not None
    assert diagnostics.cross_bound_left.value_alpha_normalized >= (
        diagnostics.epsilon_prime_used_for_bounds_alpha_normalized + rho
    )
    assert diagnostics.cross_bound_right.value_alpha_normalized >= (
        diagnostics.epsilon_prime_used_for_bounds_alpha_normalized + rho
    )


def test_nearly_unitary_inputs_are_numeric_assumptions_not_certificates():
    matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    left = _approximate_unity(1e-12)
    right = np.eye(2)
    target = _target_for_relation(matrix, left, right)

    result = transform_block_encoding(
        _source(matrix),
        matrix,
        target,
        left,
        right,
        unitarity_tolerance=1e-10,
        synthesis_tolerance=1e-10,
    )

    assert 0.0 < result.diagnostics.left_unitarity_residual < 1e-10
    assert result.diagnostics.best_cross_bound.status == "conditional_not_certified"
    assert "does not prove exact unitarity" in (
        result.diagnostics.best_cross_bound.assumptions[0]
    )
    assert result.encoding.exact is False
    assert result.encoding.error_bound is None


def test_genuinely_nonunitary_input_is_rejected():
    matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    left = np.diag([1.0, 1.1]).astype(np.complex128)
    target = _target_for_relation(matrix, left, np.eye(2))

    with pytest.raises(ValueError, match="left is not unitary"):
        transform_block_encoding(
            _source(matrix), matrix, target, left, np.eye(2)
        )


def test_complex_nonhermitian_case_retains_global_phase_and_alpha():
    matrix = np.array([[0.2j, 0.1], [-0.05j, -0.1 + 0.03j]])
    phase = np.exp(0.37j)
    left = phase * np.eye(2, dtype=np.complex128)
    right = np.eye(2, dtype=np.complex128)
    source = _source(matrix)
    target = left @ matrix @ right.conj().T

    result = transform_block_encoding(source, matrix, target, left, right)

    assert result.status == "verified_within_tolerance"
    assert result.encoding.alpha == source.alpha
    assert result.encoding.system_qubits == source.system_qubits
    assert result.encoding.ancilla_qubits == source.ancilla_qubits
    assert result.diagnostics.global_phase_ignored is False
    assert result.diagnostics.final_block_error_abs < 1e-10
    assert result.diagnostics.target_matrix_spectral_norm == pytest.approx(
        np.linalg.norm(target, ord=2)
    )


def test_padding_and_noncontiguous_registers_keep_the_same_propagation_model():
    matrix = np.array(
        [[0.2, 0.03j, 0.0], [0.0, -0.1, 0.02], [0.01j, 0.0, 0.15]],
        dtype=np.complex128,
    )
    source = _source(matrix)
    reordered_circuit = QuantumCircuit(4)
    reordered_circuit.compose(source.circuit, qubits=[2, 0, 1], inplace=True)
    reordered = BlockEncoding(
        circuit=reordered_circuit,
        alpha=source.alpha,
        system_qubits=(2, 0),
        ancilla_qubits=(1, 3),
        method_id="padded_reordered_source",
        input_shape=matrix.shape,
        exact=source.exact,
        error_bound=source.error_bound,
    )
    left = np.diag(np.exp(1j * np.array([0.1, -0.3, 0.7])))
    right = np.diag(np.exp(1j * np.array([-0.2, 0.5, 0.4])))
    target = left @ matrix @ right.conj().T

    result = transform_block_encoding(reordered, matrix, target, left, right)

    assert result.status == "verified_within_tolerance"
    assert result.encoding.system_qubits == (2, 0)
    assert result.encoding.ancilla_qubits == (1, 3)
    assert result.diagnostics.best_cross_bound.status == "conditional_not_certified"


def test_simplified_bound_is_unavailable_when_target_norm_exceeds_alpha():
    matrix = np.diag([0.5, 0.2]).astype(np.complex128)
    target = matrix.copy()
    target[0, 0] += 1e-10
    source = _source(matrix)

    result = transform_block_encoding(
        source,
        matrix,
        target,
        np.eye(2),
        np.eye(2),
        relation_tolerance=1e-8,
        verification_tolerance=1e-8,
    )

    assert result.diagnostics.target_norm_alpha_kappa > 1.0
    assert result.diagnostics.simplified_bound.status == "unavailable"
    assert result.diagnostics.simplified_bound.value_alpha_normalized is None
    assert result.diagnostics.simplified_bound.unavailable_reason is not None


def test_propagation_bounds_are_unavailable_if_source_unitarity_fails(monkeypatch):
    matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    source = _source(matrix)
    real_verifier = verify_block_encoding
    call_count = 0

    def verifier_with_nonunitary_source(*args, **kwargs):
        nonlocal call_count
        report = real_verifier(*args, **kwargs)
        call_count += 1
        if call_count == 1:
            return replace(
                report,
                status="failed",
                unitarity_error=1e-3,
                warnings=("Injected source unitarity failure for diagnostics.",),
            )
        return report

    monkeypatch.setattr(
        unitary_transform, "verify_block_encoding", verifier_with_nonunitary_source
    )
    result = transform_block_encoding(
        source, matrix, matrix, np.eye(2), np.eye(2)
    )

    assert result.status == "failed"
    assert result.diagnostics.cross_bound_left.status == "unavailable"
    assert result.diagnostics.cross_bound_right.status == "unavailable"
    assert result.diagnostics.best_cross_bound.value_alpha_normalized is None
    assert result.diagnostics.best_cross_bound.unavailable_reason is not None


def test_a_measured_bound_violation_fails_the_result(monkeypatch):
    matrix = np.diag([0.2, 0.1]).astype(np.complex128)
    source = _source(matrix, error_bound=0.0)
    identity = np.eye(2, dtype=np.complex128)
    real_verifier = verify_block_encoding
    call_count = 0

    def verifier_with_corrupted_final_block(*args, **kwargs):
        nonlocal call_count
        report = real_verifier(*args, **kwargs)
        call_count += 1
        if call_count == 1:
            return report
        assert report.block is not None
        corrupted_block = report.block.copy()
        corrupted_block[0, 0] += 0.1
        expected = np.zeros_like(corrupted_block)
        expected[:2, :2] = matrix
        reconstructed = source.alpha * corrupted_block
        difference = expected - reconstructed
        error = float(np.linalg.norm(difference, ord=2))
        return replace(
            report,
            status="failed",
            block=corrupted_block,
            block_error=error,
            relative_error=error / np.linalg.norm(expected, ord=2),
            reconstructed_matrix=reconstructed,
            difference_matrix=difference,
        )

    monkeypatch.setattr(
        unitary_transform, "verify_block_encoding", verifier_with_corrupted_final_block
    )
    result = transform_block_encoding(
        source, matrix, matrix, identity, identity
    )

    assert result.status == "failed"
    assert result.diagnostics.best_cross_bound.measured_error_covered is False
    assert any("exceeds at least one" in warning for warning in result.encoding.warnings)

