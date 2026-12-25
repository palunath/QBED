from types import SimpleNamespace

import numpy as np
import pytest

from qbed.benchmarker import (
    CandidateRequest,
    ComparisonConfig,
    generate_matrix_families,
    pareto_front,
    run_candidates,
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
    assert record.library_versions == dict(run.library_versions)
    assert (
        record.config["benchmark"]["seed_transpiler"]
        == run.config.benchmark.seed_transpiler
    )
    assert (
        record.config["verification_tolerance"]
        == run.config.verification_tolerance
    )
    benchmark_metadata = record.benchmarks[0]
    assert benchmark_metadata["transpiled_size"] == run.benchmarks[0].transpiled_size
    assert benchmark_metadata["source_verification"]["tolerance"] == (
        run.benchmarks[0].source_verification.tolerance
    )
    assert benchmark_metadata["transpiled_verification"]["tolerance"] == (
        run.benchmarks[0].transpiled_verification.tolerance
    )
    assert store.list_comparisons()[0].comparison_id == record.comparison_id
    assert archive.startswith(b"PK")


def test_comparison_store_keeps_same_builder_variants_separate(tmp_path):
    matrix = np.diag([1.0, -0.5, 0.25, -0.125])
    run = run_candidates(
        matrix,
        candidates=(
            CandidateRequest("d2_diagonal", {"encoding": "ry_rz"}),
            CandidateRequest("d2_diagonal", {"encoding": "signed_ry"}),
            CandidateRequest("unknown_builder"),
        ),
    )
    store = ComparisonStore(tmp_path / "candidate-comparisons")

    record = store.save(
        run,
        provenance={"case_id": "signed-diagonal", "seed": 19},
        pareto_objectives=("alpha",),
    )
    loaded = store.load(record.comparison_id)
    candidate_ids = {item.candidate_id for item in run.benchmarks}

    assert record.run_kind == "candidate_campaign"
    assert record.provenance == {"case_id": "signed-diagonal", "seed": 19}
    assert set(loaded.circuits) == candidate_ids
    assert {
        item["candidate_id"] for item in record.benchmarks
    } == candidate_ids
    assert {
        item["candidate_id"]
        for item in record.outcomes
        if item["candidate_id"] is not None
    } == candidate_ids
    assert len(record.pareto_candidate_ids) == 2
    assert len(
        {
            record.artifacts["circuits"][candidate_id]["source"]
            for candidate_id in candidate_ids
        }
    ) == 2
    assert {
        dict(item["parameters"])["encoding"] for item in record.benchmarks
    } == {"ry_rz", "signed_ry"}
    assert len(
        {
            item["canonical_options"]
            for item in record.outcomes
            if item["benchmark"] is not None
        }
    ) == 2
    assert next(
        item for item in record.outcomes if item["method_id"] == "unknown_builder"
    )["status"] == "error"
    assert all(item["canonical_parameters"] for item in record.benchmarks)


def test_comparison_store_persists_builder_warnings_separately(tmp_path):
    matrix = np.array([[1.0, 0.25], [0.0, 0.5]])
    run = run_candidates(
        matrix,
        candidates=(CandidateRequest("svd_dilation"),),
    )
    store = ComparisonStore(tmp_path / "warning-comparisons")

    record = store.save(run)
    benchmark_metadata = record.benchmarks[0]
    outcome_metadata = record.outcomes[0]["benchmark"]

    assert benchmark_metadata["builder_warnings"]
    assert tuple(benchmark_metadata["builder_warnings"]) == tuple(
        outcome_metadata["builder_warnings"]
    )
    assert benchmark_metadata["prior_art"] == outcome_metadata["prior_art"]
    assert "numerically measured" in benchmark_metadata["builder_warnings"][0]
    assert "numerically measured" not in benchmark_metadata[
        "source_verification"
    ]["warnings"]


def test_comparison_store_records_and_checks_matrix_fingerprint(tmp_path):
    matrix = np.diag([1.0, -0.5])
    store = ComparisonStore(tmp_path / "fingerprinted-comparisons")
    run = run_method_comparison(matrix)

    first = store.save(run)
    second = store.save(run)

    assert first.matrix_dtype == np.dtype(np.complex128).str
    assert first.matrix_sha256 is not None and len(first.matrix_sha256) == 64
    assert first.matrix_sha256 == second.matrix_sha256
    assert first.qbed_git_commit is None or (
        len(first.qbed_git_commit) in (40, 64)
        and all(character in "0123456789abcdef" for character in first.qbed_git_commit)
    )

    matrix_path = (
        tmp_path / "fingerprinted-comparisons" / first.comparison_id / "matrix.npz"
    )
    with np.load(matrix_path, allow_pickle=False) as archive:
        altered = archive["input_matrix"].copy()
    altered[0, 0] += 0.25
    np.savez_compressed(matrix_path, input_matrix=altered)

    with pytest.raises(ValueError, match="SHA-256"):
        store.load(first.comparison_id)


def test_comparison_store_loads_metadata_without_phase_b_fields(tmp_path):
    import json

    matrix = np.diag([1.0, 0.5])
    store = ComparisonStore(tmp_path / "legacy-comparisons")
    run = run_method_comparison(matrix)
    record = store.save(run)
    metadata_path = (
        tmp_path / "legacy-comparisons" / record.comparison_id / "metadata.json"
    )
    payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    for key in (
        "matrix_dtype",
        "matrix_sha256",
        "qbed_git_commit",
        "run_kind",
        "outcomes",
        "pareto_candidate_ids",
    ):
        payload.pop(key, None)
    comparison_dir = metadata_path.parent
    for method_id, paths in payload["artifacts"]["circuits"].items():
        legacy_source = f"{method_id}_source.qpy"
        legacy_transpiled = f"{method_id}_transpiled.qpy"
        (comparison_dir / paths["source"]).rename(comparison_dir / legacy_source)
        (comparison_dir / paths["transpiled"]).rename(
            comparison_dir / legacy_transpiled
        )
        payload["artifacts"]["circuits"][method_id] = {
            "source": legacy_source,
            "transpiled": legacy_transpiled,
        }
    for benchmark in payload["benchmarks"]:
        benchmark.pop("builder_warnings", None)
        benchmark.pop("prior_art", None)
        benchmark.pop("canonical_parameters", None)
    metadata_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    loaded = store.load(record.comparison_id)

    assert np.array_equal(loaded.matrix, matrix)
    assert loaded.metadata.matrix_sha256 is None
    assert loaded.metadata.run_kind == "method_comparison"
    assert set(loaded.circuits) == {item.method_id for item in run.benchmarks}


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
