import numpy as np
import pytest
from qiskit import transpile

from qbed.benchmarker import BenchmarkConfig, ComparisonConfig, run_method_comparison
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.verifier import verify_block_encoding

_BASIS = ["rz", "sx", "x", "cx"]


@pytest.mark.parametrize("optimization_level", [0, 1, 2, 3])
def test_verifier_applies_final_permutation_exactly_once(optimization_level):
    diagonal = np.diag([0.9, -0.3, 0.5, 0.1])
    circuit, alpha = build_diagonal_block_encoding(diagonal)
    circuit.swap(0, 1)
    swap = np.zeros((4, 4))
    for index in range(4):
        swap[((index & 1) << 1) | ((index >> 1) & 1), index] = 1.0
    target = swap @ diagonal

    transpiled = transpile(
        circuit,
        basis_gates=_BASIS,
        optimization_level=optimization_level,
        seed_transpiler=0,
    )
    report = verify_block_encoding(
        transpiled, target, alpha, system_qubits=(0, 1), ancilla_qubits=(2,)
    )

    assert report.status == "verified_within_tolerance"
    assert report.block_error is not None and report.block_error < 1e-12


@pytest.mark.parametrize("optimization_level", [2, 3])
def test_fable_comparison_respects_transpiler_layout(optimization_level):
    pytest.importorskip("fable")
    matrix = np.random.default_rng(42).normal(size=(4, 4))
    config = ComparisonConfig(
        benchmark=BenchmarkConfig(
            seed_transpiler=0,
            optimization_level=optimization_level,
            basis_gates=tuple(_BASIS),
        )
    )

    run = run_method_comparison(matrix, method_ids=("fable",), config=config)

    fable = run.benchmarks[0]
    assert fable.source_verification.status == "verified_within_tolerance"
    assert fable.transpiled_circuit.layout is not None
    assert fable.transpiled_verification.status == "verified_within_tolerance"
    assert fable.transpiled_verification.block_error < 1e-10


def test_source_and_transpiled_tolerances_are_distinct_and_recorded():
    matrix = np.diag([1.0, 1.0 - 1e-13])
    config = ComparisonConfig(
        benchmark=BenchmarkConfig(
            seed_transpiler=0,
            optimization_level=2,
            basis_gates=tuple(_BASIS),
        ),
        verification_tolerance=1e-10,
        transpiled_verification_tolerance=1e-14,
    )

    run = run_method_comparison(
        matrix, method_ids=("d2_diagonal",), config=config
    )
    benchmark = run.benchmarks[0]

    assert benchmark.source_verification.status == "verified_within_tolerance"
    assert benchmark.source_verification.tolerance == 1e-10
    assert benchmark.transpiled_verification.status == "failed"
    assert benchmark.transpiled_verification.block_error > 1e-14
    assert benchmark.transpiled_verification.tolerance == 1e-14
    exported = run.to_dict()
    assert exported["config"]["transpiled_verification_tolerance"] == 1e-14
    assert exported["benchmarks"][0]["transpiled_verification"]["tolerance"] == 1e-14


def test_transpiled_tolerance_is_validated():
    with pytest.raises(ValueError, match="transpiled_verification_tolerance"):
        ComparisonConfig(transpiled_verification_tolerance=-1.0)
    assert ComparisonConfig().transpiled_verification_tolerance is None
