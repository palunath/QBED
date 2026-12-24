"""Common description of a constructed block encoding."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re

from qiskit import QuantumCircuit

_METHOD_ID = re.compile(r"[a-z0-9_]+")


@dataclass(frozen=True)
class BlockEncoding:
    """A circuit whose ancilla-zero block approximates ``matrix / alpha``.

    ``error_bound`` bounds ``||A - alpha * block||_2`` when known.
    ``system_qubits`` are listed in logical low-to-high order.
    """

    circuit: QuantumCircuit
    alpha: float
    system_qubits: tuple[int, ...]
    ancilla_qubits: tuple[int, ...]
    method_id: str
    variant: str = ""
    input_shape: tuple[int, int] = (0, 0)
    exact: bool = True
    error_bound: float | None = 0.0
    parameters: tuple[tuple[str, object], ...] = ()
    warnings: tuple[str, ...] = ()
    construction_seconds: float = 0.0
    implementation_version: str = "QBED"
    prior_art: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.circuit, QuantumCircuit):
            raise TypeError("circuit must be a QuantumCircuit.")
        alpha = float(self.alpha)
        if not math.isfinite(alpha) or alpha <= 0.0:
            raise ValueError("alpha must be finite and positive.")
        system = tuple(int(index) for index in self.system_qubits)
        ancilla = tuple(int(index) for index in self.ancilla_qubits)
        if not ancilla:
            raise ValueError("ancilla_qubits must contain at least one qubit.")
        if len(set(system)) != len(system) or len(set(ancilla)) != len(ancilla):
            raise ValueError("system_qubits and ancilla_qubits must not repeat indices.")
        if set(system).intersection(ancilla):
            raise ValueError("system_qubits and ancilla_qubits must be disjoint.")
        if set(system).union(ancilla) != set(range(self.circuit.num_qubits)):
            raise ValueError(
                "system_qubits and ancilla_qubits must partition all circuit qubits."
            )
        if not _METHOD_ID.fullmatch(self.method_id):
            raise ValueError("method_id must be a non-empty [a-z0-9_] identifier.")
        if self.error_bound is not None:
            bound = float(self.error_bound)
            if not math.isfinite(bound) or bound < 0.0:
                raise ValueError("error_bound must be None or finite and non-negative.")
            object.__setattr__(self, "error_bound", bound)
        if not math.isfinite(self.construction_seconds) or self.construction_seconds < 0.0:
            raise ValueError("construction_seconds must be finite and non-negative.")
        object.__setattr__(self, "alpha", alpha)
        object.__setattr__(self, "system_qubits", system)
        object.__setattr__(self, "ancilla_qubits", ancilla)
        object.__setattr__(self, "parameters", tuple(self.parameters))
        object.__setattr__(self, "warnings", tuple(self.warnings))

    @property
    def candidate_id(self) -> str:
        """Unique key of this candidate, including its circuit variant."""
        return self.method_id if not self.variant else f"{self.method_id}@{self.variant}"

    @property
    def num_qubits(self) -> int:
        return int(self.circuit.num_qubits)

    @property
    def num_ancillas(self) -> int:
        return len(self.ancilla_qubits)


__all__ = ["BlockEncoding"]
