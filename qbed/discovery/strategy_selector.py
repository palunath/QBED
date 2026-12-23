"""Compatibility-first strategy selection with no heuristic score."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable

import numpy as np
from numpy.typing import ArrayLike

from qbed.builders.fable_adapter import fable_package_version
from qbed.discovery.matrix_analyzer import (
    MatrixAnalysisConfig,
    MatrixProperties,
    analyze_matrix,
)
from qbed.discovery.method_registry import METHODS, MethodSpec, MethodStatus


@dataclass(frozen=True)
class StrategyAssessment:
    """Compatibility and executable status for a registered strategy."""

    method_id: str
    name: str
    status: MethodStatus
    matrix_compatible: bool
    within_resource_limit: bool | None
    runnable: bool
    reason: str
    published: bool
    external_implementation: bool
    qbed_integrated: bool
    independently_verified: bool

    def to_dict(self) -> dict[str, object]:
        values = asdict(self)
        values["status"] = self.status.value
        return values


def _is_exactly_diagonal(matrix: np.ndarray) -> bool:
    if matrix.shape[0] != matrix.shape[1]:
        return False
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    return bool(np.count_nonzero(off_diagonal) == 0)


def _compatible(
    method: MethodSpec,
    matrix: np.ndarray,
    properties: MatrixProperties,
) -> tuple[bool, str]:
    if not properties.finite or matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1]:
        return False, "Requires a finite square matrix."

    dimension = int(matrix.shape[0])
    if method.method_id == "d2_diagonal":
        if not _is_exactly_diagonal(matrix):
            return (
                False,
                "The verified D2 builder requires exact zeros off the main diagonal.",
            )
        return True, "Exact diagonal input is supported by the verified D2 builder."

    if method.method_id == "fable":
        return True, "Finite square input is supported by the optional FABLE adapter."

    if method.method_id == "sparse_be":
        if (
            dimension == 2
            and properties.is_symmetric
            and bool(np.all(matrix.imag == 0.0))
        ):
            return True, "Real symmetric 2x2 pattern matches external scope; no QBED adapter."
        return False, "The external implementation supports only selected sparse patterns."

    if method.qbed_integrated:
        return True, "Integrated method supports this input."
    return False, "No QBED adapter is integrated; this registry entry is informational only."


def select_strategies(
    matrix: ArrayLike,
    *,
    config: MatrixAnalysisConfig | None = None,
    max_dense_qubits: int = 9,
    method_ids: Iterable[str] | None = None,
) -> tuple[StrategyAssessment, ...]:
    """Rank no methods; report explicit compatibility and runtime evidence."""
    if max_dense_qubits < 1:
        raise ValueError("max_dense_qubits must be positive.")
    values = np.asarray(matrix)
    properties = analyze_matrix(values, config=config)
    selected_ids = None if method_ids is None else set(method_ids)
    unknown_ids = selected_ids.difference(method.method_id for method in METHODS) if selected_ids else set()
    if unknown_ids:
        raise ValueError(f"Unknown method ids: {', '.join(sorted(unknown_ids))}.")

    assessments = []
    for method in METHODS:
        if selected_ids is not None and method.method_id not in selected_ids:
            continue
        compatible, reason = _compatible(
            method,
            values,
            properties,
        )
        within_resource_limit: bool | None = None
        runtime_available = True
        if method.qbed_integrated:
            dimension = int(values.shape[0])
            if method.method_id == "d2_diagonal":
                required_qubits = (dimension - 1).bit_length() + 1
                within_resource_limit = required_qubits <= max_dense_qubits
            elif method.method_id == "fable":
                padded_dimension = 1 << (dimension - 1).bit_length()
                system_qubits = padded_dimension.bit_length() - 1
                required_qubits = 2 * system_qubits + 1
                within_resource_limit = required_qubits <= max_dense_qubits
                runtime_available = fable_package_version() is not None
            if compatible and not within_resource_limit:
                reason = (
                    f"{method.name} exceeds the {max_dense_qubits}-qubit "
                    "dense-verification limit."
                )
            elif compatible and not runtime_available:
                reason = (
                    "Install requirements-fable.txt to enable the optional "
                    "upstream adapter."
                )
        runnable = (
            compatible
            and within_resource_limit is not False
            and runtime_available
            and method.qbed_integrated
        )
        assessments.append(
            StrategyAssessment(
                method_id=method.method_id,
                name=method.name,
                status=method.status,
                matrix_compatible=compatible,
                within_resource_limit=within_resource_limit,
                runnable=runnable,
                reason=reason,
                published=method.published,
                external_implementation=method.external_implementation,
                qbed_integrated=method.qbed_integrated,
                independently_verified=method.independently_verified,
            )
        )
    return tuple(assessments)


__all__ = ["StrategyAssessment", "select_strategies"]
