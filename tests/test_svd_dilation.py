import numpy as np
import pytest
from qiskit import transpile
from qiskit.quantum_info import Operator

from qbed.benchmarker import (
    counting_lower_bound_two_qubit_gates,
    generic_block_parameters,
)
from qbed.builders import SvdDilationBuilder, build_svd_dilation_block_encoding
from qbed.builders.svd_dilation import synthesize_unitary_checked
from qbed.verifier import verify_block_encoding

_ELEMENTARY = {"cx", "h", "rx", "ry", "rz", "u", "x"}


def _verify(encoding, matrix, tolerance=1e-10):
    return verify_block_encoding(
        encoding.circuit,
        matrix,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        tolerance=tolerance * max(1.0, encoding.alpha),
    )


def _cx_count(encoding):
    transpiled = transpile(
        encoding.circuit,
        basis_gates=["rz", "sx", "x", "cx"],
        optimization_level=0,
        seed_transpiler=0,
    )
    return int(transpiled.count_ops().get("cx", 0))


@pytest.mark.parametrize("num_system", [1, 2, 3, 4])
@pytest.mark.parametrize("complex_entries", [False, True])
def test_dense_matrices_have_one_ancilla_and_optimal_spectral_normalization(
    num_system, complex_entries
):
    rng = np.random.default_rng(100 * num_system + int(complex_entries))
    dimension = 1 << num_system
    matrix = rng.normal(size=(dimension, dimension))
    if complex_entries:
        matrix = matrix + 1j * rng.normal(size=(dimension, dimension))

    encoding = build_svd_dilation_block_encoding(matrix)

    assert encoding.method_id == "svd_dilation"
    assert encoding.num_qubits == num_system + 1
    assert encoding.num_ancillas == 1
    assert encoding.alpha == pytest.approx(np.linalg.norm(matrix, ord=2), rel=1e-12)
    assert encoding.error_bound is None
    assert encoding.exact is True
    assert set(encoding.circuit.count_ops()).issubset(_ELEMENTARY)
    report = _verify(encoding, matrix)
    assert report.status == "verified_within_tolerance"
    assert report.block_error == pytest.approx(
        dict(encoding.parameters)["full_block_error"], abs=1e-14
    )


def test_single_qubit_dense_reference_attains_the_generic_cx_count_bound():
    rng = np.random.default_rng(7)
    matrix = rng.normal(size=(2, 2)) + 1j * rng.normal(size=(2, 2))

    encoding = build_svd_dilation_block_encoding(matrix)

    lower_bound = counting_lower_bound_two_qubit_gates(
        generic_block_parameters(1), total_qubits=2
    )
    assert encoding.variant == "one_cx"
    assert _cx_count(encoding) == lower_bound == 1
    report = _verify(encoding, matrix)
    assert report.status == "verified_within_tolerance"
    assert report.unitarity_error <= 1e-10


def test_unitary_subcircuits_are_checked_and_dense_verification_includes_nine_qubits():
    rng = np.random.default_rng(91)
    raw = rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4))
    unitary, _ = np.linalg.qr(raw)
    circuit, measured_error = synthesize_unitary_checked(unitary)
    boundary_matrix = np.eye(256)
    boundary = build_svd_dilation_block_encoding(boundary_matrix)
    boundary_report = _verify(boundary, boundary_matrix)

    assert measured_error == pytest.approx(
        np.linalg.norm(Operator(circuit).data - unitary, ord=2), abs=1e-15
    )
    assert measured_error < 1e-12
    assert boundary.num_qubits == 9
    assert boundary_report.status == "verified_within_tolerance"
    with pytest.raises(ValueError, match="not unitary"):
        synthesize_unitary_checked(np.ones((2, 2)))


@pytest.mark.parametrize("rank", [1, 2])
def test_low_rank_matrices_are_verified_without_truncating_singular_values(rank):
    rng = np.random.default_rng(30 + rank)
    left = rng.normal(size=(4, rank)) + 1j * rng.normal(size=(4, rank))
    right = rng.normal(size=(rank, 4)) + 1j * rng.normal(size=(rank, 4))
    matrix = left @ right

    encoding = build_svd_dilation_block_encoding(matrix)

    assert dict(encoding.parameters)["numerical_rank"] == rank
    assert encoding.error_bound is None
    assert _verify(encoding, matrix).status == "verified_within_tolerance"


def test_nearly_singular_and_degenerate_spectra_are_not_rotated_as_zero():
    nearly_singular = np.diag([1.0, 1e-14, 0.5, 0.2])
    degenerate = np.diag([1.0, 1.0, 0.5, 0.5])

    for matrix in (nearly_singular, degenerate):
        encoding = build_svd_dilation_block_encoding(matrix)
        report = _verify(encoding, matrix)
        assert report.status == "verified_within_tolerance"
        assert encoding.error_bound is None
        assert report.block_error < 1e-10

    assert dict(
        build_svd_dilation_block_encoding(nearly_singular).parameters
    )["numerical_rank"] == 3


@pytest.mark.parametrize(
    "matrix",
    [
        np.zeros((4, 4)),
        np.zeros((1, 1)),
        np.array([[-2.5]]),
        np.array([[3j]]),
        np.arange(9.0).reshape(3, 3) - 4.0,
        np.arange(25.0).reshape(5, 5) * (1 + 0.5j) - 3,
        np.array([[1e150, 2e150], [0.0, -1e150]]),
    ],
)
def test_zero_scalar_and_non_power_of_two_matrices_are_verified(matrix):
    encoding = build_svd_dilation_block_encoding(matrix)

    assert encoding.input_shape == matrix.shape
    assert encoding.num_qubits == max(1, (matrix.shape[0] - 1).bit_length()) + 1
    if not np.any(matrix):
        assert encoding.alpha == 1.0 and encoding.variant == "zero"
    else:
        assert encoding.alpha == pytest.approx(np.linalg.norm(matrix, ord=2), rel=1e-12)
    assert _verify(encoding, matrix).status == "verified_within_tolerance"


def test_builder_registration_and_invalid_inputs():
    builder = SvdDilationBuilder()

    assert builder.assess(np.eye(4)).required_qubits == 3
    assert builder.assess(np.ones((2, 3))).applicable is False
    with pytest.raises(ValueError, match="square"):
        build_svd_dilation_block_encoding(np.ones((2, 3)))
    with pytest.raises(TypeError, match="numeric"):
        build_svd_dilation_block_encoding(np.array([["a"]]))
    with pytest.raises(ValueError, match="finite"):
        build_svd_dilation_block_encoding(np.array([[np.inf]]))
    with pytest.raises(ValueError, match="synthesis_tolerance"):
        build_svd_dilation_block_encoding(np.eye(2), synthesis_tolerance=-1.0)
    with pytest.raises(ValueError, match="max_synthesis_attempts"):
        build_svd_dilation_block_encoding(np.eye(2), max_synthesis_attempts=0)
    with pytest.raises(ValueError, match="limited to"):
        build_svd_dilation_block_encoding(np.eye(512))
    with pytest.raises(RuntimeError, match="complete-block verification"):
        build_svd_dilation_block_encoding(
            np.random.default_rng(100).normal(size=(4, 4)),
            synthesis_tolerance=0.0,
            max_synthesis_attempts=2,
        )
