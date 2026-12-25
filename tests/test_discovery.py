import numpy as np
import pytest

from qbed.builders.fable_adapter import fable_package_version
from qbed.core import registered_builders
from qbed.discovery import METHODS, analyze_matrix, assess_methods, select_strategies


def test_matrix_analysis_reports_real_properties_and_methods():
    matrix = np.diag([1.0, -0.5, 0.0])

    properties = analyze_matrix(matrix)
    methods = {item.name: item for item in assess_methods(properties)}

    assert properties.shape == (3, 3)
    assert properties.rank == 2
    assert properties.is_diagonal is True
    assert properties.is_exactly_diagonal is True
    assert properties.is_hermitian is True
    assert properties.is_unitary is False
    assert properties.spectral_norm == pytest.approx(1.0)
    assert properties.frobenius_norm == pytest.approx(np.sqrt(1.25))
    assert methods["D2 diagonal"].status == "available"
    assert methods["D3 sparse"].status == "not_implemented"
    assert methods["FABLE"].status == (
        "available" if fable_package_version() else "not_implemented"
    )


def test_non_diagonal_and_rectangular_matrices_do_not_claim_d2_compatibility():
    non_diagonal = analyze_matrix(np.array([[1.0, 0.5], [0.0, 1.0]]))
    rectangular = analyze_matrix(np.ones((2, 3)))

    assert {
        item.name: item.status for item in assess_methods(non_diagonal)
    }["D2 diagonal"] == "incompatible"
    assert {
        item.name: item.status for item in assess_methods(rectangular)
    }["D2 diagonal"] == "incompatible"


def test_tolerance_detected_diagonal_is_not_admissible_for_exact_d2():
    matrix = np.array([[1.0, 1e-14], [0.0, 0.5]])
    properties = analyze_matrix(matrix)
    legacy_assessments = {
        item.name: item for item in assess_methods(properties)
    }
    strategy = {
        item.method_id: item for item in select_strategies(matrix)
    }["d2_diagonal"]

    assert properties.is_diagonal is True
    assert properties.is_exactly_diagonal is False
    assert legacy_assessments["D2 diagonal"].status == "incompatible"
    assert "exactly zero" in legacy_assessments["D2 diagonal"].reason
    assert strategy.matrix_compatible is False


def test_integrated_scientific_methods_have_executable_builder_entries():
    builder_ids = {builder.method_id for builder in registered_builders()}
    integrated_ids = {
        method.method_id for method in METHODS if method.qbed_integrated
    }

    assert integrated_ids <= builder_ids
    assert {"d2_diagonal", "fable", "svd_dilation"} <= builder_ids


def test_large_analysis_skips_expensive_dense_quantities():
    properties = analyze_matrix(np.eye(8), max_dense_elements=16)

    assert properties.rank is None
    assert properties.spectral_norm is None
    assert properties.is_unitary is None
    assert properties.frobenius_norm == pytest.approx(np.sqrt(8.0))
    assert properties.warnings


def test_analysis_reports_complex_modulus_and_norm_overflow_without_crashing():
    complex_overflow = analyze_matrix(
        np.array([[complex(1.7e308, 1.7e308)]], dtype=np.complex128)
    )
    norm_overflow = analyze_matrix(np.full((2, 2), 1.7e308))

    assert complex_overflow.finite is True
    assert complex_overflow.maximum_magnitude is None
    assert complex_overflow.warnings
    assert norm_overflow.frobenius_norm is None
    assert norm_overflow.spectral_norm is None
    assert norm_overflow.warnings


@pytest.mark.parametrize("matrix", [np.empty((0, 2)), np.array([["x"]])])
def test_invalid_matrix_input_is_rejected(matrix):
    with pytest.raises((TypeError, ValueError)):
        analyze_matrix(matrix)
