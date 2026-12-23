"""Reproduce a small complex D2 block-encoding experiment."""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.verifier import verify_block_encoding


def main() -> int:
    matrix = np.diag([1.0, 0.5 + 0.25j, -0.5, -1.0])
    circuit, alpha = build_diagonal_block_encoding(matrix)
    report = verify_block_encoding(circuit, matrix, alpha)
    if report.block is None:
        print("Block extraction was impossible within the configured dense limit.")
        return 1

    print("========== QBED FIRST EXPERIMENT ==========")
    print("\nInput matrix:")
    print(matrix)
    print("\nAlpha:", alpha)
    print("\nExtracted ancilla-zero block:")
    print(np.round(report.block, 8))
    print("\nSpectral block error:", report.block_error)
    print("Unitarity error:", report.unitarity_error)
    print("Verification status:", report.status)
    print("\nCircuit operations:")
    for instruction in circuit.data:
        qubits = tuple(
            circuit.find_bit(qubit).index for qubit in instruction.qubits
        )
        parameters = ", ".join(f"{float(value):.8g}" for value in instruction.operation.params)
        print(f"{instruction.operation.name}({parameters}) on qubits {qubits}")
    return 0 if report.status == "verified_within_tolerance" else 1


if __name__ == "__main__":
    raise SystemExit(main())
