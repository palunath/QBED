"""Optional adapter for the upstream ``fable-circuits`` implementation."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
import math
from time import perf_counter

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit


class FableDependencyError(ImportError):
    """Raised when the optional upstream FABLE package is unavailable."""


@dataclass(frozen=True)
class FableBuild:
    """An upstream FABLE circuit with independently checkable register data."""

    circuit: QuantumCircuit
    package_scale: float
    alpha: float
    system_qubits: tuple[int, ...]
    ancilla_qubits: tuple[int, ...]
    input_shape: tuple[int, int]
    padded_dimension: int
    compression_threshold: float
    package_version: str
    construction_seconds: float


def fable_package_version() -> str | None:
    """Return the installed distribution version, without importing FABLE."""
    try:
        return version("fable-circuits")
    except PackageNotFoundError:
        return None


def build_fable_block_encoding(
    matrix: ArrayLike,
    *,
    compression_threshold: float = 0.0,
    max_total_qubits: int = 9,
) -> FableBuild:
    """Build a bounded FABLE circuit without copying or modifying its source.

    Upstream FABLE returns a coefficient scale ``s`` and encodes the padded
    matrix as ``A / (s * padded_dimension)``. Its compression threshold applies
    to transformed Walsh rotation angles, not input-matrix entries.
    """
    try:
        from fable import fable as upstream_fable
    except ImportError as error:
        raise FableDependencyError(
            "FABLE is optional; install requirements-fable.txt to enable it."
        ) from error

    if not math.isfinite(compression_threshold) or compression_threshold < 0.0:
        raise ValueError("compression_threshold must be finite and non-negative.")
    if max_total_qubits < 1:
        raise ValueError("max_total_qubits must be positive.")
    values = np.asarray(matrix)
    if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
        raise ValueError("FABLE requires a non-empty square matrix.")
    if values.dtype.kind not in "iufc":
        raise TypeError("FABLE requires numeric matrix entries.")
    values = np.asarray(values, dtype=np.complex128)
    if not np.all(np.isfinite(values)):
        raise ValueError("FABLE requires finite matrix entries.")

    dimension = int(values.shape[0])
    padded_dimension = 1 << (dimension - 1).bit_length()
    system_count = padded_dimension.bit_length() - 1
    total_qubits = 2 * system_count + 1
    if total_qubits > max_total_qubits:
        raise ValueError(
            f"FABLE would require {total_qubits} qubits; the configured dense "
            f"verification limit is {max_total_qubits}."
        )

    started = perf_counter()
    circuit, package_scale = upstream_fable(values, compression_threshold)
    construction_seconds = perf_counter() - started
    if not isinstance(circuit, QuantumCircuit):
        raise TypeError("The installed FABLE package did not return a Qiskit circuit.")
    if not math.isfinite(float(package_scale)) or float(package_scale) <= 0.0:
        raise ValueError("FABLE returned an invalid normalization scale.")
    if circuit.num_qubits != total_qubits:
        raise ValueError(
            "FABLE circuit size differs from the documented register layout: "
            f"expected {total_qubits}, got {circuit.num_qubits}."
        )

    return FableBuild(
        circuit=circuit,
        package_scale=float(package_scale),
        alpha=float(package_scale) * padded_dimension,
        system_qubits=tuple(range(system_count)),
        ancilla_qubits=tuple(range(system_count, total_qubits)),
        input_shape=(dimension, dimension),
        padded_dimension=padded_dimension,
        compression_threshold=float(compression_threshold),
        package_version=fable_package_version() or "unknown",
        construction_seconds=construction_seconds,
    )


__all__ = [
    "FableBuild",
    "FableDependencyError",
    "build_fable_block_encoding",
    "fable_package_version",
]
