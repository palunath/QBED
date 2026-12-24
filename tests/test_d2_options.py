import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.verifier import block_error_bound, verify_block_encoding


def _verify(circuit, matrix, alpha, error_bound=None, tolerance=1e-10):
    return verify_block_encoding(
        circuit,
        matrix,
        alpha,
        system_qubits=tuple(range(circuit.num_qubits - 1)),
        ancilla_qubits=(circuit.num_qubits - 1,),
        theoretical_error_bound=error_bound,
        tolerance=tolerance,
    )


@pytest.mark.parametrize("dimension", [1, 2, 3, 4, 8, 16, 32])
def test_signed_ry_exactly_encodes_positive_and_negative_real_diagonals(dimension):
    rng = np.random.default_rng(dimension)
    diagonal = rng.uniform(-1.0, 1.0, size=dimension)
    matrix = np.diag(diagonal)
    padded = 1 << max(0, (dimension - 1).bit_length())

    legacy, legacy_alpha = build_diagonal_block_encoding(matrix)
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix,
        encoding="signed_ry",
        cx_pruning=True,
        return_report=True,
    )

    assert alpha == legacy_alpha
    assert report.encoding == "signed_ry" and report.cx_pruning is True
    assert set(circuit.count_ops()).issubset({"ry", "cx"})
    assert circuit.count_ops().get("cx", 0) <= padded
    if dimension > 1:
        assert legacy.count_ops().get("cx", 0) == 2 * padded
    assert _verify(circuit, matrix, alpha).status == "verified_within_tolerance"


def test_default_d2_options_preserve_the_historical_circuit():
    matrix = np.diag([0.8, -0.4j, 0.3 + 0.2j, -1.0])
    default, default_alpha = build_diagonal_block_encoding(matrix)
    explicit, explicit_alpha = build_diagonal_block_encoding(
        matrix, encoding="ry_rz", cx_pruning=False
    )

    assert default_alpha == explicit_alpha
    assert Operator(default).equiv(Operator(explicit))


def test_cx_parity_pruning_is_an_exact_identity():
    rng = np.random.default_rng(17)
    diagonal = rng.normal(size=8) + 1j * rng.normal(size=8)
    matrix = np.diag(diagonal)
    unpruned, alpha = build_diagonal_block_encoding(matrix)
    pruned, pruned_alpha = build_diagonal_block_encoding(matrix, cx_pruning=True)

    assert pruned_alpha == alpha
    assert Operator(unpruned).equiv(Operator(pruned))
    assert pruned.count_ops().get("cx", 0) <= unpruned.count_ops().get("cx", 0)
    assert _verify(pruned, matrix, alpha).status == "verified_within_tolerance"


@pytest.mark.parametrize("dimension", [2, 4, 16])
def test_identity_has_no_gates_with_exact_pruning(dimension):
    matrix = np.eye(dimension)

    circuit, alpha = build_diagonal_block_encoding(
        matrix, encoding="auto", cx_pruning=True
    )

    assert alpha == 1.0
    assert circuit.size() == 0
    assert _verify(circuit, matrix, alpha).block_error == 0.0


def test_auto_keeps_complex_phase_multiplexer_and_refuses_invalid_encoding():
    matrix = np.diag([0.5 + 0.25j, -0.2j, 0.3, -1.0])
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix, encoding="auto", cx_pruning=True, return_report=True
    )

    assert report.encoding == "ry_rz"
    assert circuit.count_ops().get("rz", 0) > 0
    assert _verify(circuit, matrix, alpha).status == "verified_within_tolerance"
    with pytest.raises(ValueError, match="signed_ry"):
        build_diagonal_block_encoding(np.diag([1.0, 1j]), encoding="signed_ry")
    with pytest.raises(ValueError, match="encoding"):
        build_diagonal_block_encoding(np.eye(2), encoding="unknown")


def test_approximate_mode_reports_measurable_omissions_and_covers_error():
    matrix = np.diag([1.0, 0.99, 0.98, 0.97])
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix,
        mode="approximate",
        rotation_tolerance=0.05,
        encoding="auto",
        cx_pruning=True,
        return_report=True,
    )
    bound = block_error_bound(alpha, report)
    verification = _verify(
        circuit, matrix, alpha, error_bound=bound, tolerance=1e-10
    )

    assert report.omitted_rotations
    assert any(0.04 <= abs(item.angle) <= 0.05 for item in report.omitted_rotations)
    assert verification.block_error > 1e-3
    assert verification.theoretical_bound_covers_error is True
    assert verification.status == "failed"
    assert report.mode == "approximate"


def test_approximate_mode_with_entry_truncation_is_not_exact():
    matrix = np.diag([1.0, 1e-3, 0.0])
    circuit, alpha, report = build_diagonal_block_encoding(
        matrix,
        mode="approximate",
        tolerance=1e-2,
        encoding="auto",
        cx_pruning=True,
        return_report=True,
    )
    bound = block_error_bound(alpha, report)

    assert report.truncated_entries == ((1, 1),)
    assert bound == pytest.approx(1e-3)
    assert _verify(
        circuit, matrix, alpha, error_bound=bound, tolerance=1e-10
    ).theoretical_bound_covers_error is True
