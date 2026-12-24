"""Interface shared by block-encoding builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

import numpy as np

from qbed.core.block_encoding import BlockEncoding


@dataclass(frozen=True)
class Applicability:
    """Whether a builder accepts a matrix and the evidence for that decision."""

    applicable: bool
    reason: str
    required_qubits: int | None = None
    evidence: tuple[tuple[str, float], ...] = ()


@runtime_checkable
class Builder(Protocol):
    """A named construction that assesses and builds one matrix."""

    method_id: str
    name: str
    prior_art: str

    def assess(self, matrix: np.ndarray) -> Applicability: ...

    def build(self, matrix: np.ndarray, **options: object) -> BlockEncoding: ...


__all__ = ["Applicability", "Builder"]
