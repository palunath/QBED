from types import SimpleNamespace

from qbed.benchmarker import pareto_front


def _candidate(candidate_id, size, alpha):
    return SimpleNamespace(
        candidate_id=candidate_id,
        alpha=alpha,
        transpiled_size=size,
        transpiled_depth=size,
        transpiled_two_qubit_gate_count=size // 2,
        transpiled_verification_error=1e-12,
        construction_seconds=1.0,
        transpilation_seconds=1.0,
        transpiled_verification=SimpleNamespace(status="verified_within_tolerance"),
    )


def test_pareto_compares_variants_and_does_not_require_method_id_fallback():
    front = pareto_front(
        (_candidate("svd_dilation@a", 10, 1.0), _candidate("svd_dilation@b", 20, 2.0)),
        objectives=("transpiled_size", "alpha"),
    )

    assert [item.candidate_id for item in front] == ["svd_dilation@a"]
