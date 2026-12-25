import numpy as np

from qbed.benchmarker import (
    CandidateRequest,
    ComparisonConfig,
    pareto_front,
    run_candidates,
)
from qbed.core import registered_builders


def test_default_engine_runs_every_registered_builder_or_reports_inapplicability():
    matrix = np.diag([1.0, -0.5])

    run = run_candidates(matrix)

    assert {item.request.method_id for item in run.outcomes} == {
        builder.method_id for builder in registered_builders()
    }
    assert {item.method_id for item in run.benchmarks} >= {
        "d2_diagonal",
        "svd_dilation",
    }
    assert all(item.status in {"completed", "inapplicable", "error"} for item in run.outcomes)
    assert all(
        item.transpiled_verification.status == "verified_within_tolerance"
        for item in run.benchmarks
    )
    assert run.to_dict()["matrix_shape"] == [2, 2]


def test_candidate_benchmark_preserves_builder_warnings_and_prior_art():
    run = run_candidates(
        np.eye(2),
        candidates=(CandidateRequest("svd_dilation"),),
    )

    benchmark = run.benchmarks[0]
    exported = benchmark.to_dict()

    assert run.outcomes[0].status == "completed"
    assert benchmark.builder_warnings
    assert "numerically measured" in benchmark.builder_warnings[0]
    assert benchmark.prior_art
    assert exported["builder_warnings"] == benchmark.builder_warnings
    assert exported["prior_art"] == benchmark.prior_art
    assert exported["source_verification"]["warnings"] == list(
        benchmark.source_verification.warnings
    )


def test_variants_of_one_builder_keep_distinct_ids_and_enter_pareto_comparison():
    matrix = np.diag([1.0, -0.5, 0.25, -0.125])
    requests = (
        CandidateRequest("d2_diagonal", {"encoding": "ry_rz", "cx_pruning": False}),
        CandidateRequest("d2_diagonal", {"encoding": "signed_ry", "cx_pruning": True}),
    )

    run = run_candidates(matrix, candidates=requests)
    front = pareto_front(run.benchmarks, objectives=("alpha",))

    assert all(item.status == "completed" for item in run.outcomes)
    assert len({item.candidate_id for item in run.outcomes}) == 2
    assert len(front) == 2
    assert all(item.exact for item in run.benchmarks)


def test_candidate_option_identity_is_canonical_across_mapping_order():
    first = CandidateRequest(
        "d2_diagonal",
        {"encoding": "signed_ry", "cx_pruning": True},
    )
    second = CandidateRequest(
        "d2_diagonal",
        {"cx_pruning": True, "encoding": "signed_ry"},
    )

    assert first.canonical_options == second.canonical_options
    assert CandidateRequest(
        "d2_diagonal", {"value": 1.0 + 2.0j}
    ).canonical_options != CandidateRequest(
        "d2_diagonal", {"value": {"__complex__": [1.0, 2.0]}}
    ).canonical_options


def test_inapplicable_and_failed_candidates_do_not_stop_the_campaign():
    matrix = np.array([[1.0, 0.25], [0.0, 0.5]])
    requests = (
        CandidateRequest("d2_diagonal"),
        CandidateRequest("svd_dilation", {"max_synthesis_attempts": 0}),
        CandidateRequest("unknown_builder"),
        CandidateRequest("svd_dilation"),
    )

    run = run_candidates(matrix, candidates=requests)

    assert [item.status for item in run.outcomes] == [
        "inapplicable",
        "error",
        "error",
        "completed",
    ]
    assert "max_synthesis_attempts" in run.outcomes[1].error
    assert "Unknown builder" in run.outcomes[2].error
    assert len(run.benchmarks) == 1
    assert run.benchmarks[0].method_id == "svd_dilation"
    assert run.outcomes[0].reason == "Requires an exactly diagonal matrix."


def test_rotation_tolerance_participates_in_identity_and_approximation_status():
    matrix = np.diag([1.0, 0.99, 0.98, 0.97])
    requests = (
        CandidateRequest(
            "d2_diagonal",
            {"mode": "approximate", "rotation_tolerance": 0.0},
        ),
        CandidateRequest(
            "d2_diagonal",
            {"mode": "approximate", "rotation_tolerance": 0.05},
        ),
    )

    run = run_candidates(
        matrix,
        candidates=requests,
        config=ComparisonConfig(verification_tolerance=0.1),
    )

    assert all(item.status == "completed" for item in run.outcomes)
    assert len({item.candidate_id for item in run.outcomes}) == 2
    assert [item.exact for item in run.benchmarks] == [True, False]
    assert run.benchmarks[1].error_bound is not None
    assert run.benchmarks[1].source_verification.block_error > 1e-3
    assert len(pareto_front(run.benchmarks, objectives=("alpha",))) == 2


def test_dense_qubit_cap_marks_svd_candidate_inapplicable_before_building():
    run = run_candidates(
        np.eye(256),
        candidates=(CandidateRequest("svd_dilation"),),
        config=ComparisonConfig(max_dense_qubits=8),
    )

    assert run.outcomes[0].status == "inapplicable"
    assert run.outcomes[0].assessment.required_qubits == 9
    assert "limited to 8" in run.outcomes[0].reason
    assert run.benchmarks == ()
