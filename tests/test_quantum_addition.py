import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qbed.benchmarker import BenchmarkConfig
from qbed.desktop.quantum_addition import build_quantum_addition
from qbed.verifier import extract_ancilla_block


@pytest.mark.parametrize(
    ("matrix_a", "matrix_b"),
    [
        (
            np.diag([1.0, -0.5]),
            np.diag([0.25, 0.75]),
        ),
        (
            np.diag([1.0, 0.5, -0.25, 0.75]),
            np.diag([-0.5, 0.25, 1.0, -0.75]),
        ),
        (
            np.diag([1.0, -0.5, 0.25]),
            np.diag([0.25, 0.75, -0.25]),
        ),
    ],
)
def test_lcu_addition_verifies_padded_block_and_reports_metrics(matrix_a, matrix_b):
    config = BenchmarkConfig(
        seed_transpiler=17,
        optimization_level=0,
        basis_gates=("rz", "sx", "x", "cx"),
    )

    result = build_quantum_addition(
        matrix_a,
        matrix_b,
        benchmark_config=config,
        verification_tolerance=1e-10,
    )

    assert result.status == "verified_within_tolerance"
    assert result.encoding_a.encoding.method_id == "d2_diagonal"
    assert result.encoding_b.encoding.method_id == "d2_diagonal"
    assert result.alpha_theoretical == pytest.approx(
        result.encoding_a.encoding.alpha + result.encoding_b.encoding.alpha
    )
    assert result.exact is False
    assert result.error_bound_abs is None
    assert len(result.ancilla_qubits) == 1 + max(
        len(result.encoding_a.encoding.ancilla_qubits),
        len(result.encoding_b.encoding.ancilla_qubits),
    )
    assert result.benchmark_config == config
    assert result.encoding_a.benchmark_config == config
    assert result.encoding_b.benchmark_config == config

    system_dimension = 1 << len(result.system_qubits)
    expected = np.zeros((system_dimension, system_dimension), dtype=np.complex128)
    expected[: matrix_a.shape[0], : matrix_a.shape[1]] = matrix_a + matrix_b
    assert np.allclose(
        result.source_verification.block,
        expected / result.alpha_theoretical,
        atol=1e-10,
    )
    expected_difference = expected - result.alpha_theoretical * result.source_verification.block
    assert result.source_verification.block_error == pytest.approx(
        np.linalg.norm(expected_difference, ord=2)
    )
    assert (
        result.source_verification.block_error / result.alpha_theoretical
        == pytest.approx(
            np.linalg.norm(expected / result.alpha_theoretical - result.source_verification.block, ord=2)
        )
    )
    assert np.linalg.norm(
        result.source_verification.difference_matrix, ord="fro"
    ) == pytest.approx(np.linalg.norm(expected_difference, ord="fro"))
    assert result.status == result.transpiled_verification.status

    for circuit in (
        result.encoding_a.encoding.circuit,
        result.encoding_b.encoding.circuit,
        result.circuit,
        result.transpiled_circuit,
    ):
        operator = Operator(circuit).data
        assert np.allclose(
            operator.conj().T @ operator,
            np.eye(operator.shape[0]),
            atol=1e-10,
        )
    lcu_operator = Operator(result.circuit).data
    operator_block = extract_ancilla_block(
        lcu_operator,
        system_qubits=result.system_qubits,
        ancilla_qubits=result.ancilla_qubits,
    )
    assert np.allclose(operator_block, result.source_verification.block, atol=1e-12)
    assert result.source_metrics.qubits == result.circuit.num_qubits
    assert result.source_metrics.size == result.circuit.size()
    assert result.transpiled_metrics.qubits == result.transpiled_circuit.num_qubits
    assert result.transpiled_metrics.two_qubit_gates == sum(
        instruction.operation.num_qubits == 2
        for instruction in result.transpiled_circuit.data
    )


def test_lcu_preparation_and_unpreparation_use_normalization_weights():
    matrix_a = np.diag([2.0, 0.5])
    matrix_b = np.diag([0.25, -0.25])

    result = build_quantum_addition(matrix_a, matrix_b)

    preparation = Operator(result.preparation_circuit).data
    unpreparation = Operator(result.unpreparation_circuit).data
    initial_state = preparation[:, 0]
    selection_bit = len(result.system_qubits)
    expected_a = np.sqrt(result.encoding_a.encoding.alpha / result.alpha_theoretical)
    expected_b = np.sqrt(result.encoding_b.encoding.alpha / result.alpha_theoretical)

    assert initial_state[0] == pytest.approx(expected_a)
    assert initial_state[1 << selection_bit] == pytest.approx(expected_b)
    assert np.count_nonzero(np.abs(initial_state) > 1e-12) == 2
    assert np.allclose(unpreparation, preparation.conj().T, atol=1e-12)
    assert result.preparation_circuit.count_ops() == {"ry": 1}
    assert result.unpreparation_circuit.count_ops() == {"ry": 1}
    operation_names = [item.operation.name for item in result.circuit.data]
    assert operation_names[0] == "ry"
    assert operation_names[-1] == "ry"
    select_names = [item.operation.name for item in result.select_circuit.data]
    assert operation_names[1:-1] == select_names
    assert [
        item.operation.ctrl_state for item in result.select_circuit.data
    ] == [0, 1]


def test_complex_hermitian_and_nonhermitian_inputs_use_supported_builders():
    matrix_a = np.array([[1 + 0.5j, 0], [0, -0.25j]])
    matrix_b = np.array([[0.5, 0.2j], [-0.2j, -0.25]])

    hermitian_result = build_quantum_addition(matrix_a, matrix_b)
    assert hermitian_result.encoding_a.encoding.method_id == "d2_diagonal"
    assert hermitian_result.encoding_b.encoding.method_id == "svd_dilation"
    assert hermitian_result.status == "verified_within_tolerance"
    assert np.allclose(
        hermitian_result.source_verification.block,
        (matrix_a + matrix_b) / hermitian_result.alpha_theoretical,
        atol=1e-10,
    )

    nonhermitian = np.array([[0.1 + 0.3j, 0.25], [-0.5j, -0.2]])
    result = build_quantum_addition(nonhermitian, np.zeros((2, 2)))
    assert result.encoding_a.encoding.method_id == "svd_dilation"
    assert result.status == "verified_within_tolerance"
    assert np.allclose(
        result.source_verification.block,
        nonhermitian / result.alpha_theoretical,
        atol=1e-10,
    )


def test_zero_matrices_produce_a_valid_zero_block_and_positive_normalization():
    zeros = np.zeros((2, 2), dtype=np.complex128)

    result = build_quantum_addition(zeros, zeros)

    assert result.status == "verified_within_tolerance"
    assert result.alpha_theoretical > 0.0
    assert np.allclose(result.source_verification.block, 0.0, atol=1e-12)
    assert result.source_verification.block_error == pytest.approx(0.0, abs=1e-12)


def test_incompatible_shapes_and_lcu_qubit_limit_are_rejected():
    with pytest.raises(ValueError, match="dimensions must match"):
        build_quantum_addition(np.eye(2), np.eye(4))

    with pytest.raises(ValueError, match="non-empty square"):
        build_quantum_addition(np.ones((2, 3)), np.ones((2, 3)))

    with pytest.raises(ValueError, match="not finite"):
        build_quantum_addition(
            np.diag([1e308, 1e308]),
            np.diag([1e308, 1e308]),
        )

    with pytest.raises(ValueError, match="LCU circuit requires"):
        build_quantum_addition(np.eye(2), np.eye(2), max_dense_qubits=2)
