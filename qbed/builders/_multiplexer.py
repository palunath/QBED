"""Shared Walsh-Hadamard and Gray-code uniformly controlled rotations."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal, Sequence

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Qubit


@dataclass(frozen=True)
class OmittedRotation:
    """A multiplexed rotation omitted by approximate synthesis."""

    family: Literal["ry", "rz"]
    walsh_index: int
    angle: float
    operator_distance_bound: float


def fwht(values: np.ndarray) -> np.ndarray:
    """Return the unnormalized Walsh-Hadamard transform of a vector."""
    transformed = np.array(values, dtype=np.float64, copy=True)
    if transformed.ndim != 1 or transformed.size == 0:
        raise ValueError("FWHT input must be a non-empty vector.")
    if transformed.size & (transformed.size - 1):
        raise ValueError("FWHT input length must be a power of two.")

    width = 1
    while width < transformed.size:
        blocks = transformed.reshape(-1, 2 * width)
        left = blocks[:, :width].copy()
        right = blocks[:, width:].copy()
        blocks[:, :width] = left + right
        blocks[:, width:] = left - right
        width *= 2
    return transformed


def rotation_distance_bound(angle: float) -> float:
    """Return ``||R(angle) - I||_2`` for an RY or RZ rotation."""
    return 2.0 * abs(math.sin(angle / 4.0))


def append_multiplexed_rotation(
    circuit: QuantumCircuit,
    controls: Sequence[Qubit],
    target: Qubit,
    coefficients: np.ndarray,
    family: Literal["ry", "rz"],
    rotation_tolerance: float,
    omitted: list[OmittedRotation],
    *,
    cx_pruning: bool = False,
) -> None:
    """Append a Gray-code uniformly controlled rotation.

    When a rotation is omitted, adjacent CX gates on the same target can be
    combined by parity. CX gates with this common target commute and are
    involutions, so this changes no unitary other than the requested omissions.
    """
    gray_code = [index ^ (index >> 1) for index in range(coefficients.size)]
    append_rotation = circuit.ry if family == "ry" else circuit.rz
    pending_mask = 0

    def flush_pending() -> None:
        nonlocal pending_mask
        control_bit = 0
        while pending_mask:
            if pending_mask & 1:
                circuit.cx(controls[control_bit], target)
            pending_mask >>= 1
            control_bit += 1

    for position, walsh_index in enumerate(gray_code):
        angle = float(coefficients[walsh_index])
        omit = (
            rotation_tolerance > 0.0
            and angle != 0.0
            and abs(angle) <= rotation_tolerance
        )
        if omit:
            omitted.append(
                OmittedRotation(
                    family=family,
                    walsh_index=walsh_index,
                    angle=angle,
                    operator_distance_bound=rotation_distance_bound(angle),
                )
            )
        elif angle != 0.0:
            if cx_pruning:
                flush_pending()
            append_rotation(angle, target)

        next_position = (position + 1) % len(gray_code)
        changed_mask = walsh_index ^ gray_code[next_position]
        if changed_mask:
            control_bit = changed_mask.bit_length() - 1
            if cx_pruning:
                pending_mask ^= 1 << control_bit
            else:
                circuit.cx(controls[control_bit], target)
    if cx_pruning:
        flush_pending()


__all__ = [
    "OmittedRotation",
    "append_multiplexed_rotation",
    "fwht",
    "rotation_distance_bound",
]
