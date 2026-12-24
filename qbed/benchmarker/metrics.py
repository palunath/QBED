"""Normalization-aware resource metrics and a generic parameter-count bound."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit


def spectral_norm(matrix: ArrayLike) -> float:
    """Return the largest singular value of a finite, non-empty matrix."""
    raw = np.asarray(matrix)
    if raw.ndim != 2 or raw.size == 0:
        raise ValueError("spectral_norm requires a non-empty matrix.")
    if raw.dtype.kind not in "iufc":
        raise TypeError("spectral_norm requires numeric matrix entries.")
    values = np.asarray(raw, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("spectral_norm requires finite entries.")
    scale = float(np.max(np.abs(values)))
    if scale == 0.0:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        return scale * float(np.linalg.norm(values / scale, ord=2))


def alpha_over_spectral_norm(alpha: float, matrix: ArrayLike) -> float | None:
    """Return ``alpha / ||A||_2``; return ``None`` for zero or overflowing norm."""
    if not math.isfinite(alpha) or alpha <= 0.0:
        raise ValueError("alpha must be finite and positive.")
    norm = spectral_norm(matrix)
    if norm == 0.0 or not math.isfinite(norm):
        return None
    return float(alpha) / norm


def two_qubit_gate_count(circuit: QuantumCircuit) -> int:
    """Count instructions acting on exactly two qubits."""
    return sum(len(instruction.qubits) == 2 for instruction in circuit.data)


def generic_block_parameters(
    num_system_qubits: int, *, complex_entries: bool = True
) -> int:
    """Return real parameters in an unstructured ``2**n`` square matrix."""
    if num_system_qubits < 0:
        raise ValueError("num_system_qubits must be non-negative.")
    return (2 if complex_entries else 1) * 4**num_system_qubits


def counting_lower_bound_two_qubit_gates(
    real_parameters: int, total_qubits: int
) -> int:
    """Parameter-count lower bound for a generic fixed-normalization family.

    Assumes arbitrary one-qubit gates and CX entanglers, with at most
    ``3*q + 4*k`` continuous parameters for ``q`` circuit qubits and ``k`` CX
    gates. It is an asymptotic/generic-family bound, not a minimum for an
    individual matrix. It should only be compared to CX counts under a
    compatible gate model; it is not a universal bound for arbitrary
    two-qubit gate counts or downstream algorithm cost.
    """
    if real_parameters < 0:
        raise ValueError("real_parameters must be non-negative.")
    if total_qubits < 1:
        raise ValueError("total_qubits must be positive.")
    return max(0, math.ceil((real_parameters - 3 * total_qubits) / 4))


__all__ = [
    "alpha_over_spectral_norm",
    "counting_lower_bound_two_qubit_gates",
    "generic_block_parameters",
    "spectral_norm",
    "two_qubit_gate_count",
]
