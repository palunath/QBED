import numpy as np
import pytest
from qiskit import QuantumCircuit

from qbed.benchmarker import (
    alpha_over_spectral_norm,
    counting_lower_bound_two_qubit_gates,
    generic_block_parameters,
    pareto_front,
    run_method_comparison,
    spectral_norm,
    two_qubit_gate_count,
)


def test_spectral_norm_and_alpha_ratio_handle_zero_and_large_values():
    assert spectral_norm(np.diag([3.0, -4.0])) == pytest.approx(4.0)
    assert spectral_norm(np.zeros((2, 2))) == 0.0
    assert spectral_norm(np.diag([1e200, 1e-200])) == pytest.approx(1e200)
    assert alpha_over_spectral_norm(2.0, np.eye(2)) == pytest.approx(2.0)
    assert alpha_over_spectral_norm(1.0, np.zeros((2, 2))) is None
    with pytest.raises(ValueError, match="alpha"):
        alpha_over_spectral_norm(0.0, np.eye(2))
    with pytest.raises(ValueError, match="finite"):
        spectral_norm(np.array([[np.nan]]))
    with pytest.raises(TypeError, match="numeric"):
        spectral_norm(np.array([["not numeric"]]))


def test_parameter_count_bound_is_generic_and_matches_reference_values():
    bounds = [
        counting_lower_bound_two_qubit_gates(generic_block_parameters(n), n + 1)
        for n in range(1, 7)
    ]

    assert bounds == [1, 6, 29, 125, 508, 2043]
    assert counting_lower_bound_two_qubit_gates(3, 2) == 0
    assert generic_block_parameters(2, complex_entries=False) == 16
    with pytest.raises(ValueError):
        counting_lower_bound_two_qubit_gates(-1, 2)
    with pytest.raises(ValueError):
        counting_lower_bound_two_qubit_gates(4, 0)


def test_two_qubit_gate_count_counts_exactly_two_qubit_instructions():
    circuit = QuantumCircuit(3)
    circuit.h(0)
    circuit.cx(0, 1)
    circuit.cp(0.3, 1, 2)
    circuit.ccx(0, 1, 2)

    assert two_qubit_gate_count(circuit) == 2


def test_legacy_comparison_reports_normalization_aware_metrics():
    run = run_method_comparison(np.diag([1.0, 0.5]))

    assert run.benchmarks
    d2 = next(item for item in run.benchmarks if item.method_id == "d2_diagonal")
    assert dict(d2.parameters) == {
        "cx_pruning": False,
        "encoding": "ry_rz",
        "mode": "exact",
        "rotation_tolerance": 0.0,
        "tolerance": 0.0,
    }
    for item in run.benchmarks:
        assert item.variant == "" and item.candidate_id == item.method_id
        assert item.total_qubits == item.source_circuit.num_qubits
        assert item.ancilla_count == item.total_qubits - 1
        assert item.spectral_norm == pytest.approx(1.0)
        assert item.alpha_over_spectral_norm >= 1.0 - 1e-12
        assert item.alpha_weighted_two_qubit_count == pytest.approx(
            item.alpha_over_spectral_norm * item.transpiled_two_qubit_gate_count
        )
        exported = item.to_dict()
        assert exported["candidate_id"] == item.method_id
        assert exported["alpha_over_spectral_norm"] == item.alpha_over_spectral_norm
        assert "canonical_parameters" in exported

    front = pareto_front(
        run.benchmarks,
        objectives=("alpha_weighted_two_qubit_count", "total_qubits"),
    )
    assert [item.candidate_id for item in front] == ["d2_diagonal"]


def test_zero_matrix_ratio_is_undefined_and_not_in_ratio_pareto_front():
    run = run_method_comparison(np.zeros((2, 2)))

    d2 = {item.method_id: item for item in run.benchmarks}["d2_diagonal"]
    assert d2.alpha_over_spectral_norm is None
    assert d2.alpha_weighted_two_qubit_count is None
    assert pareto_front(
        run.benchmarks, objectives=("alpha_over_spectral_norm",)
    ) == ()
