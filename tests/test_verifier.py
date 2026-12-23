import numpy as np

from qiskit import QuantumCircuit

from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.verifier import (
    block_error_bound,
    extract_ancilla_block,
    verify_block_encoding,
    verify_controlled_circuit,
)


def test_independent_verifier_checks_non_power_of_two_encoding():
    matrix = np.diag([0.75 + 0.1j, -0.5j, 0.0])
    circuit, alpha, approximation = build_diagonal_block_encoding(
        matrix, return_report=True
    )

    report = verify_block_encoding(
        circuit,
        matrix,
        alpha,
        theoretical_error_bound=block_error_bound(alpha, approximation),
    )

    assert report.status == "verified_within_tolerance"
    assert report.unitarity_error is not None and report.unitarity_error < 1e-12
    assert report.block_error is not None and report.block_error < 1e-12
    assert report.theoretical_bound_covers_error is True
    assert report.block is not None and report.block.shape == (4, 4)
    assert any("not a proof" in warning for warning in report.warnings)


def test_verifier_extracts_block_when_ancilla_is_not_the_last_qubit():
    matrix = np.diag([1.0, -0.5, 0.25, 0.0])
    source, alpha = build_diagonal_block_encoding(matrix)
    reordered = QuantumCircuit(3)
    reordered.compose(source, qubits=[2, 0, 1], inplace=True)

    report = verify_block_encoding(
        reordered,
        matrix,
        alpha,
        system_qubits=[2, 0],
        ancilla_qubits=[1],
    )

    assert report.status == "verified_within_tolerance"
    assert report.block_error is not None and report.block_error < 1e-12
    unitary = np.eye(8, dtype=complex)
    assert extract_ancilla_block(
        unitary, system_qubits=[2, 0], ancilla_qubits=[1]
    ).shape == (4, 4)


def test_verifier_fails_for_wrong_scaling_and_honors_dense_limit():
    matrix = np.diag([1.0, 0.5])
    circuit, alpha = build_diagonal_block_encoding(matrix)

    failed = verify_block_encoding(circuit, matrix, alpha * 2.0)
    impossible = verify_block_encoding(
        circuit, matrix, alpha, max_dense_qubits=1
    )

    assert failed.status == "failed"
    assert failed.block_error is not None and failed.block_error > 0.1
    assert impossible.status == "impossible"
    assert impossible.block is None


def test_verifier_compares_controlled_circuit_with_explicit_control_position():
    circuit, _ = build_diagonal_block_encoding(np.diag([1.0, -0.5]))
    controlled = circuit.control(1)

    report = verify_controlled_circuit(
        circuit, controlled, control_qubit=0
    )

    assert report.status == "verified_within_tolerance"
    assert report.operator_error is not None and report.operator_error < 1e-12
    assert report.unitarity_error is not None and report.unitarity_error < 1e-12


def test_controlled_verifier_accounts_for_global_phase():
    circuit = QuantumCircuit(1, global_phase=0.37)
    circuit.ry(0.4, 0)
    controlled = circuit.control(1)

    report = verify_controlled_circuit(
        circuit, controlled, control_qubit=0
    )

    assert report.status == "verified_within_tolerance"
    assert report.operator_error is not None and report.operator_error < 1e-12


def test_approximation_bound_adds_disjoint_source_and_rotation_terms():
    matrix = np.diag([1.0, 0.99999])
    _, alpha, approximation = build_diagonal_block_encoding(
        matrix,
        mode="approximate",
        rotation_tolerance=0.01,
        return_report=True,
    )

    bound = block_error_bound(alpha, approximation)

    assert bound == approximation.input_error_spectral_upper_bound + (
        alpha * approximation.rotation_operator_error_bound
    )
    report = verify_block_encoding(
        build_diagonal_block_encoding(
            matrix, mode="approximate", rotation_tolerance=0.01
        )[0],
        matrix,
        alpha,
        theoretical_error_bound=bound,
    )
    assert report.theoretical_bound_covers_error is True
