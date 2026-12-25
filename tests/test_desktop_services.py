import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qbed.benchmarker import BenchmarkConfig
from qbed.builders import fable_package_version
from qbed.desktop.build_service import available_methods, build_block_encoding
from qbed.desktop.matrix_operations import (
    execute_operation,
    generate_matrix,
    inspect_matrix,
)
from qbed.desktop.storage import DesktopExperimentStore


def test_complex_operations_and_shape_errors_are_explicit():
    matrix_a = np.array([[1 + 1j, 2], [0, -1j]])
    matrix_b = np.array([[0, 1j], [2, 3]])

    product = execute_operation("multiply", matrix_a, matrix_b)
    adjoint = execute_operation("adjoint", matrix_a)

    assert product.expression == "A B"
    assert np.allclose(product.matrix, matrix_a @ matrix_b)
    assert np.allclose(adjoint.matrix, matrix_a.conj().T)
    with pytest.raises(ValueError, match="equal shapes"):
        execute_operation("add", matrix_a, np.eye(3))
    with pytest.raises(ValueError, match="A.columns"):
        execute_operation("multiply", np.ones((2, 3)), np.ones((2, 2)))


def test_inverse_singularity_and_spectral_hypothesis_are_reported():
    singular = np.array([[1.0, 2.0], [2.0, 4.0]])

    with pytest.raises(ValueError, match="singular"):
        execute_operation("inverse", singular)
    with pytest.raises(ValueError, match="Hermitian"):
        execute_operation("spectral", np.array([[1.0, 2.0], [0.0, 1.0]]))

    hermitian = np.array([[1.0, 1j], [-1j, 2.0]])
    decomposition = execute_operation("spectral", hermitian)
    vectors = dict(decomposition.components)["V (eigenvectors)"]
    assert np.allclose(vectors @ decomposition.matrix @ vectors.conj().T, hermitian)


def test_matrix_decompositions_and_seeded_generators():
    matrix = np.array([[1.0, 2.0j], [3.0, 4.0]])
    svd = execute_operation("svd", matrix)
    qr = execute_operation("qr", matrix)
    regenerated = generate_matrix("random", 4, seed=31)

    assert np.allclose(
        dict(svd.components)["U"] @ svd.matrix @ dict(svd.components)["V†"],
        matrix,
    )
    assert np.allclose(dict(qr.components)["Q"] @ qr.matrix, matrix)
    assert np.array_equal(regenerated, generate_matrix("random", 4, seed=31))
    assert np.allclose(
        generate_matrix("unitary", 4, seed=4).conj().T
        @ generate_matrix("unitary", 4, seed=4),
        np.eye(4),
        atol=1e-12,
    )


def test_analysis_reuses_qbed_properties_and_labels_numerical_checks():
    matrix = np.array([[1.0, 1j], [-1j, 2.0]])

    properties, diagnostics = inspect_matrix(matrix, tolerance=1e-9)

    assert properties.is_hermitian is True
    assert diagnostics["trace"] == pytest.approx(3.0)
    assert diagnostics["is_normal_within_tolerance"] is True
    assert diagnostics["numerical_diagonalizability_check"] is True


def test_existing_builders_and_e83_are_exposed_without_new_registry_entries():
    matrix = np.array([[0.5, 0.0], [0.0, -0.25j]])
    choices = {choice.method_id: choice for choice in available_methods(matrix)}

    assert choices["d2_diagonal"].applicable is True
    assert choices["svd_dilation"].applicable is True
    assert "circulant_fourier" in choices
    assert choices["fable"].applicable is (fable_package_version() is not None)


@pytest.mark.parametrize("method_id", ["d2_diagonal", "svd_dilation"])
def test_build_service_independently_verifies_source_and_transpiled(method_id):
    matrix = np.diag([0.75, -0.2j]) if method_id == "d2_diagonal" else np.array(
        [[0.2, 0.1j], [-0.15, 0.4]]
    )
    result = build_block_encoding(
        matrix,
        method_id,
        benchmark_config=BenchmarkConfig(
            seed_transpiler=3,
            optimization_level=0,
            basis_gates=("rz", "sx", "x", "cx"),
        ),
    )

    assert result.status == "verified_within_tolerance"
    assert result.source_verification.status == "verified_within_tolerance"
    assert result.transpiled_verification.status == "verified_within_tolerance"
    assert result.encoding.alpha > 0.0
    assert result.source_metrics.qubits == result.encoding.num_qubits
    assert result.transpiled_metrics.size == result.transpiled_circuit.size()
    assert np.allclose(
        Operator(result.encoding.circuit).data.conj().T
        @ Operator(result.encoding.circuit).data,
        np.eye(1 << result.encoding.num_qubits),
        atol=1e-10,
    )


def test_build_service_calls_e83_without_registry_mutation():
    first_column = np.array([0.5, 0.2j, -0.1, 0.3], dtype=np.complex128)
    indices = np.arange(first_column.size)
    matrix = first_column[
        (indices[:, None] - indices[None, :]) % first_column.size
    ]

    result = build_block_encoding(matrix, "circulant_fourier")

    assert result.status == "verified_within_tolerance"
    assert result.encoding.method_id == "circulant_fourier"
    assert result.encoding.error_bound is None


def test_build_service_reuses_e81_and_rejects_nonunitary_input():
    matrix = np.array([[0.2, 0.1j], [0.3, -0.1]], dtype=np.complex128)
    left = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    right = np.array([[1.0, 0.0], [0.0, 1j]], dtype=np.complex128)

    result = build_block_encoding(
        matrix,
        "unitary_transform",
        left=left,
        right=right,
        source_method_id="svd_dilation",
    )

    assert result.status == "verified_within_tolerance"
    assert result.encoding.method_id == "unitary_transform"
    assert result.encoding.exact is False
    assert result.encoding.error_bound is None
    assert result.source_verification.status == "verified_within_tolerance"
    with pytest.raises(ValueError, match="unitary"):
        build_block_encoding(
            matrix,
            "unitary_transform",
            left=left,
            right=2 * np.eye(2),
        )


def test_desktop_store_round_trips_and_exports_local_experiments(tmp_path):
    matrix = np.diag([1.0, 0.5j])
    result = build_block_encoding(matrix, "d2_diagonal")
    store = DesktopExperimentStore(tmp_path / "qbed-data")
    metadata = store.save(matrix, matrix, result, operation="A", name="Initial")
    identifier = str(metadata["experiment_id"])

    loaded_metadata, arrays, circuit, transpiled = store.load(identifier)
    renamed = store.rename(identifier, "Renamed")
    duplicate = store.duplicate(identifier)
    exported = store.export_bytes(identifier)
    html_report = store.export_html(identifier)

    assert loaded_metadata["name"] == "Initial"
    assert renamed["name"] == "Renamed"
    assert np.array_equal(arrays["input_matrix"], matrix)
    assert circuit.num_qubits == result.encoding.num_qubits
    assert transpiled.num_qubits == result.transpiled_circuit.num_qubits
    assert len(exported) > 0
    assert "Renamed" in html_report
    assert duplicate["experiment_id"] != identifier
    assert len(store.list_experiments()) == 2
    store.delete(str(duplicate["experiment_id"]))
    assert len(store.list_experiments()) == 1
