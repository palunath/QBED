import numpy as np
import pytest
from qiskit import QuantumCircuit
from qiskit.quantum_info import Operator

from qbed.builders import D2Builder, FableBuilder
from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.builders.fable_adapter import build_fable_block_encoding
from qbed.core import (
    Applicability,
    BlockEncoding,
    Builder,
    get_builder,
    register_builder,
    registered_builders,
)
from qbed.verifier import verify_block_encoding


def _encoding(**overrides):
    values = {
        "circuit": QuantumCircuit(2),
        "alpha": 1.0,
        "system_qubits": (0,),
        "ancilla_qubits": (1,),
        "method_id": "demo",
    }
    values.update(overrides)
    return BlockEncoding(**values)


def test_block_encoding_reports_candidate_id_and_register_sizes():
    plain = _encoding()
    variant = _encoding(variant="signed_ry")

    assert plain.candidate_id == "demo"
    assert variant.candidate_id == "demo@signed_ry"
    assert plain.num_qubits == 2 and plain.num_ancillas == 1
    assert plain.exact is True and plain.error_bound == 0.0


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"alpha": 0.0}, "alpha"),
        ({"alpha": -1.0}, "alpha"),
        ({"alpha": float("inf")}, "alpha"),
        ({"ancilla_qubits": ()}, "ancilla_qubits"),
        ({"system_qubits": (0, 0)}, "repeat"),
        ({"system_qubits": (1,)}, "disjoint"),
        ({"system_qubits": ()}, "partition"),
        ({"method_id": ""}, "method_id"),
        ({"method_id": "Not Valid"}, "method_id"),
        ({"error_bound": -1.0}, "error_bound"),
        ({"error_bound": float("nan")}, "error_bound"),
    ],
)
def test_block_encoding_rejects_invalid_fields(overrides, message):
    with pytest.raises(ValueError, match=message):
        _encoding(**overrides)


def test_registry_lists_builders_and_rejects_duplicates():
    identifiers = [builder.method_id for builder in registered_builders()]

    assert identifiers == sorted(identifiers)
    assert {"d2_diagonal", "fable"}.issubset(identifiers)
    assert isinstance(get_builder("d2_diagonal"), Builder)
    with pytest.raises(ValueError, match="already registered"):
        register_builder(D2Builder())
    with pytest.raises(KeyError, match="Unknown builder"):
        get_builder("missing")


def test_d2_adapter_matches_the_existing_builder_and_independent_verifier():
    matrix = np.diag([1.0, 0.5 + 0.25j, -0.5, -1.0])
    builder = get_builder("d2_diagonal")
    assessment = builder.assess(matrix)
    encoding = builder.build(matrix)
    reference, alpha = build_diagonal_block_encoding(matrix)

    assert assessment == Applicability(True, "Exactly diagonal.", required_qubits=3)
    assert encoding.alpha == alpha and encoding.candidate_id == "d2_diagonal"
    assert np.allclose(
        Operator(encoding.circuit).data, Operator(reference).data, atol=1e-12
    )
    report = verify_block_encoding(
        encoding.circuit,
        matrix,
        encoding.alpha,
        system_qubits=encoding.system_qubits,
        ancilla_qubits=encoding.ancilla_qubits,
        theoretical_error_bound=encoding.error_bound,
    )
    assert report.status == "verified_within_tolerance"


def test_d2_adapter_assesses_non_diagonal_and_handles_one_by_one_input():
    builder = D2Builder()
    refused = builder.assess(np.array([[1.0, 0.1], [0.0, 1.0]]))
    scalar = builder.build(np.array([[2.0]]))

    assert refused.applicable is False
    assert refused.evidence == (("nonzero_off_diagonal_entries", 1.0),)
    assert scalar.system_qubits == ()
    assert scalar.ancilla_qubits == (0,)


def test_fable_adapter_matches_the_existing_optional_adapter():
    pytest.importorskip("fable")
    matrix = np.array([[0.5, -0.25], [0.125, 1.0]])
    builder = FableBuilder()

    encoding = builder.build(matrix)
    reference = build_fable_block_encoding(matrix)

    assert builder.assess(matrix).required_qubits == reference.circuit.num_qubits
    assert encoding.alpha == reference.alpha
    assert encoding.system_qubits == reference.system_qubits
    assert np.allclose(
        Operator(encoding.circuit).data, Operator(reference.circuit).data, atol=1e-12
    )
    assert encoding.exact is True and encoding.error_bound is None
    compressed = builder.build(matrix, compression_threshold=0.1)
    assert compressed.error_bound is None
    assert compressed.exact is False
