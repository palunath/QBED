from types import SimpleNamespace

import numpy as np
import pytest

from qbed.benchmarker import (
    ComparisonConfig,
    generate_matrix_families,
    pareto_front,
    run_method_comparison,
)
from qbed.builders.fable_adapter import (
    build_fable_block_encoding,
    fable_package_version,
)
from qbed.discovery import (
    METHODS,
    MatrixAnalysisConfig,
    analyze_matrix,
    select_strategies,
)
from qbed.experiments import ComparisonStore
from qbed.verifier import verify_block_encoding


def test_family_generation_is_deterministic_and_memory_bounded():
    first = generate_matrix_families(seed=17, dimension=4)
    second = generate_matrix_families(seed=17, dimension=4)

    assert [case.case_id for case in first] == [case.case_id for case in second]
    assert all(np.array_equal(left.matrix, right.matrix) for left, right in zip(first, second))
    assert "laplacian-2d" in {case.case_id for case in first}
    with pytest.raises(ValueError, match="working set"):
        generate_matrix_families(dimension=64, max_working_bytes=1024)


def test_default_matrix_suite_produces_only_verified_circuit_measurements():
    cases = generate_matrix_families(seed=17, dimension=4)
    executed = 0

    for case in cases:
        run = run_method_comparison(case.matrix)
        if not run.benchmarks:
            continue
        executed += 1
        assert all(
            item.transpiled_verification.status == "verified_within_tolerance"
            for item in run.benchmarks
        )

    assert executed >= 4


def test_matrix_analyzer_skips_heavy_statistics_above_structure_limit():
    properties = analyze_matrix(
        np.eye(4),
        config=MatrixAnalysisConfig(max_structure_elements=4),
    )

    assert properties.is_diagonal is None
    assert properties.coefficient_distribution.median is None
    assert properties.coefficient_distribution.percentiles == ()
    assert properties.warnings


def test_matrix_analyzer_handles_subnormal_and_extreme_symmetric_comparisons():
    subnormal = analyze_matrix(np.array([[np.nextafter(0.0, 1.0)]]))
    extreme = analyze_matrix(
        np.array([[0.0, 1.7e308], [-1.7e308, 0.0]], dtype=np.complex128)
    )

    assert subnormal.is_unitary is False
    assert extreme.is_symmetric is False


def test_selector_reports_method_status_and_enforces_exact_d2_compatibility():
    matrix = np.array([[1.0, 1e-14], [0.0, 0.5]])
    assessments = {
        item.method_id: item
        for item in select_strategies(matrix, max_dense_qubits=9)
    }

    assert assessments["d2_diagonal"].matrix_compatible is False
    assert assessments["fable"].runnable is (fable_package_version() is not None)
    assert assessments["s_fable"].runnable is False
    assert assessments["s_fable"].status.value == "REFERENCE_ONLY"
    assert {method.method_id for method in METHODS} >= {
        "d2_diagonal",
        "fable",
        "laplacian_beqc",
    }


def test_selector_separates_matrix_compatibility_from_qubit_budget():
    assessments = {
        item.method_id: item
        for item in select_strategies(np.eye(4), max_dense_qubits=4)
    }

    assert assessments["fable"].matrix_compatible is True
    assert assessments["fable"].within_resource_limit is False
    assert assessments["fable"].runnable is False
    assert assessments["d2_diagonal"].within_resource_limit is True


def test_comparison_runs_only_compatible_methods_and_returns_verified_pareto_front():
    matrix = np.diag([1.0, 0.5])
    result = run_method_comparison(matrix)
    objectives = (
        "transpiled_size",
        "transpiled_depth",
        "transpiled_two_qubit_gate_count",
        "transpiled_verification_error",
    )
    front = pareto_front(result.benchmarks, objectives=objectives)

    expected_methods = {"d2_diagonal"}
    if fable_package_version() is not None:
        expected_methods.add("fable")
    assert {item.method_id for item in result.benchmarks} == expected_methods
    assert result.benchmarks
    assert all(
        item.transpiled_verification.status == "verified_within_tolerance"
        for item in result.benchmarks
    )
    assert {item.method_id for item in front} <= {
        item.method_id for item in result.benchmarks
    }
    assert result.library_versions


def test_comparison_rejects_dense_verification_limits_above_hard_cap():
    with pytest.raises(ValueError, match="dense_qubits"):
        ComparisonConfig(max_dense_qubits=10)


def test_pareto_front_excludes_dominated_and_unverified_candidates():
    def candidate(
        method_id,
        size,
        depth,
        error,
        alpha,
        status="verified_within_tolerance",
    ):
        return SimpleNamespace(
            method_id=method_id,
            alpha=alpha,
            transpiled_size=size,
            transpiled_depth=depth,
            transpiled_two_qubit_gate_count=size // 2,
            transpiled_verification_error=error,
            construction_seconds=1.0,
            transpilation_seconds=1.0,
            transpiled_verification=SimpleNamespace(status=status),
        )

    front = pareto_front(
        (
            candidate("balanced", 10, 5, 1e-8, 1.0),
            candidate("dominated", 12, 6, 2e-8, 1.2),
            candidate("smaller", 8, 7, 1e-9, 0.8),
            candidate("unverified", 1, 1, 0.0, 0.1, status="failed"),
        ),
        objectives=(
            "transpiled_size",
            "transpiled_depth",
            "transpiled_verification_error",
            "alpha",
        ),
    )

    assert {item.method_id for item in front} == {"balanced", "smaller"}


def test_comparison_store_round_trips_matrix_metadata_and_circuits(tmp_path):
    matrix = np.diag([1.0, -0.5])
    run = run_method_comparison(matrix)
    store = ComparisonStore(tmp_path / "comparisons")

    record = store.save(
        run,
        name="diagonal fixture",
        provenance={"case_id": "diagonal-real", "seed": 17},
    )
    loaded = store.load(record.comparison_id)
    archive = store.export_bytes(record.comparison_id)

    assert record.matrix_shape == (2, 2)
    assert record.provenance == {"case_id": "diagonal-real", "seed": 17}
    assert np.array_equal(loaded.matrix, matrix)
    assert set(loaded.circuits) == {item.method_id for item in run.benchmarks}
    assert store.list_comparisons()[0].comparison_id == record.comparison_id
    assert archive.startswith(b"PK")


def test_fable_adapter_builds_verified_padded_complex_matrix():
    pytest.importorskip("fable")
    matrix = np.array(
        [[0.5 + 0.25j, 0.1j, 0.0], [0.2, -0.5j, 0.1], [0.0, 0.3j, 0.25]],
        dtype=np.complex128,
    )
    build = build_fable_block_encoding(matrix, max_total_qubits=9)
    report = verify_block_encoding(
        build.circuit,
        matrix,
        build.alpha,
        system_qubits=build.system_qubits,
        ancilla_qubits=build.ancilla_qubits,
        max_dense_qubits=9,
    )

    assert build.padded_dimension == 4
    assert build.package_version == fable_package_version()
    assert build.package_scale * build.padded_dimension == pytest.approx(build.alpha)
    assert build.alpha >= np.linalg.norm(matrix, ord=2) - 1e-12
    assert report.status == "verified_within_tolerance"
    assert report.block_error is not None


def test_fable_adapter_records_compression_and_measures_its_error():
    pytest.importorskip("fable")
    matrix = np.random.default_rng(42).normal(size=(4, 4))
    build = build_fable_block_encoding(matrix, compression_threshold=0.1)
    report = verify_block_encoding(
        build.circuit,
        matrix,
        build.alpha,
        system_qubits=build.system_qubits,
        ancilla_qubits=build.ancilla_qubits,
        max_dense_qubits=9,
    )
    scaled = build_fable_block_encoding(2.0 * np.eye(2))

    assert build.compression_threshold == 0.1
    assert report.block_error is not None and report.block_error > 1e-3
    assert report.status == "failed"
    assert scaled.alpha > 1.0


def test_fable_adapter_rejects_a_circuit_over_the_configured_qubit_budget():
    pytest.importorskip("fable")
    with pytest.raises(ValueError, match="would require"):
        build_fable_block_encoding(np.eye(8), max_total_qubits=4)
