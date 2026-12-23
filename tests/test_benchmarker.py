import numpy as np
import pytest

from qbed.benchmarker import BenchmarkConfig, benchmark_d2


def test_d2_benchmark_records_reproducible_transpilation_and_verification():
    matrix = np.diag([0.75 + 0.1j, -0.5, 0.0])
    config = BenchmarkConfig(seed_transpiler=19, optimization_level=0)

    first = benchmark_d2(matrix, config=config)
    second = benchmark_d2(matrix, config=config)

    assert first.metrics.seed_transpiler == 19
    assert first.metrics.basis_gates == ("ry", "rz", "cx", "x")
    assert first.metrics.source_gate_counts == second.metrics.source_gate_counts
    assert first.metrics.transpiled_gate_counts == second.metrics.transpiled_gate_counts
    assert first.metrics.source_verification_status == "verified_within_tolerance"
    assert first.metrics.transpiled_verification_status == "verified_within_tolerance"
    assert first.metrics.classical_preprocessing_seconds > 0.0
    assert first.metrics.circuit_synthesis_seconds >= 0.0
    assert first.metrics.construction_seconds >= (
        first.metrics.classical_preprocessing_seconds
    )
    assert first.metrics.transpilation_seconds >= 0.0
    assert first.metrics.source_size == first.circuit.size()
    assert first.metrics.transpiled_size == first.transpiled_circuit.size()
    assert first.metrics.source_depth == first.circuit.depth()
    assert first.metrics.source_two_qubit_depth >= 0
    assert dict(first.metrics.source_gate_counts).get("cu", 0) == 0
    assert first.metrics.source_verification_error == pytest.approx(
        first.metrics.transpiled_verification_error, abs=1e-12
    )


def test_benchmark_config_rejects_invalid_transpiler_settings():
    with pytest.raises(ValueError, match="seed_transpiler"):
        BenchmarkConfig(seed_transpiler=-1)
    with pytest.raises(ValueError, match="optimization_level"):
        BenchmarkConfig(optimization_level=4)
    with pytest.raises(ValueError, match="basis_gates"):
        BenchmarkConfig(basis_gates=())


@pytest.mark.parametrize("dimension", [1, 3, 8, 16])
def test_d2_benchmarks_verify_multiple_matrix_dimensions(dimension):
    matrix = np.diag(np.linspace(-1.0, 1.0, dimension))

    run = benchmark_d2(matrix)

    assert run.metrics.qubits == (dimension - 1).bit_length() + 1
    assert run.metrics.source_verification_status == "verified_within_tolerance"
    assert run.metrics.transpiled_verification_status == "verified_within_tolerance"
