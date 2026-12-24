"""Builder-interface adapters for D2 and the optional upstream FABLE method."""

from __future__ import annotations

from time import perf_counter

import numpy as np

from qbed.builders.d2_diagonal import build_diagonal_block_encoding
from qbed.builders.fable_adapter import build_fable_block_encoding, fable_package_version
from qbed.core import Applicability, BlockEncoding, register_builder
from qbed.verifier import block_error_bound


def _square_finite(matrix: np.ndarray) -> bool:
    return bool(
        matrix.ndim == 2
        and matrix.shape[0] == matrix.shape[1]
        and matrix.shape[0] > 0
        and matrix.dtype.kind in "iufc"
        and np.all(np.isfinite(matrix))
    )


def _padded_qubits(dimension: int) -> int:
    return (dimension - 1).bit_length()


class D2Builder:
    """Exact or approximate one-ancilla encoder for diagonal matrices."""

    method_id = "d2_diagonal"
    name = "D2 diagonal"
    prior_art = "Uniformly controlled rotations (Möttönen et al., 2004); QBED D2."

    def assess(self, matrix: np.ndarray) -> Applicability:
        values = np.asarray(matrix)
        if not _square_finite(values):
            return Applicability(False, "Requires a finite, non-empty square matrix.")
        off_diagonal = np.array(values, dtype=np.complex128, copy=True)
        np.fill_diagonal(off_diagonal, 0.0)
        count = int(np.count_nonzero(off_diagonal))
        if count:
            return Applicability(
                False,
                "Requires an exactly diagonal matrix.",
                evidence=(("nonzero_off_diagonal_entries", float(count)),),
            )
        return Applicability(
            True,
            "Exactly diagonal.",
            required_qubits=_padded_qubits(int(values.shape[0])) + 1,
        )

    def build(self, matrix: np.ndarray, **options: object) -> BlockEncoding:
        started = perf_counter()
        circuit, alpha, report = build_diagonal_block_encoding(
            matrix, return_report=True, **options
        )
        elapsed = perf_counter() - started
        system = circuit.num_qubits - 1
        effective_options: dict[str, object] = {
            "mode": "exact",
            "tolerance": 0.0,
            "rotation_tolerance": 0.0,
            "encoding": "ry_rz",
            "cx_pruning": False,
        }
        effective_options.update(options)
        variant = ",".join(
            f"{key}={effective_options[key]}"
            for key in sorted(effective_options)
            if effective_options[key]
            != {
                "mode": "exact",
                "tolerance": 0.0,
                "rotation_tolerance": 0.0,
                "encoding": "ry_rz",
                "cx_pruning": False,
            }[key]
        )
        exact = not report.truncated_entries and not report.omitted_rotations
        return BlockEncoding(
            circuit=circuit,
            alpha=alpha,
            system_qubits=tuple(range(system)),
            ancilla_qubits=(system,),
            method_id=self.method_id,
            variant=variant,
            input_shape=tuple(int(size) for size in np.asarray(matrix).shape),
            exact=exact,
            error_bound=block_error_bound(alpha, report),
            parameters=tuple(sorted(effective_options.items())),
            warnings=tuple(report.numerical_warnings),
            construction_seconds=elapsed,
            prior_art=self.prior_art,
        )


class FableBuilder:
    """Adapter for the optional upstream FABLE package."""

    method_id = "fable"
    name = "FABLE"
    prior_art = "Camps and Van Beeumen, FABLE (2022), doi:10.1109/QCE53715.2022.00029."

    def assess(self, matrix: np.ndarray) -> Applicability:
        values = np.asarray(matrix)
        if not _square_finite(values):
            return Applicability(False, "Requires a finite, non-empty square matrix.")
        if fable_package_version() is None:
            return Applicability(
                False, "The optional fable-circuits package is not installed."
            )
        system = _padded_qubits(int(values.shape[0]))
        return Applicability(
            True,
            "Any finite square matrix.",
            required_qubits=2 * system + 1,
        )

    def build(self, matrix: np.ndarray, **options: object) -> BlockEncoding:
        build = build_fable_block_encoding(matrix, **options)
        exact = build.compression_threshold == 0.0
        variant = (
            ""
            if exact
            else f"compression_threshold={build.compression_threshold:g}"
        )
        parameters = {
            "compression_threshold": build.compression_threshold,
            "max_total_qubits": int(options.get("max_total_qubits", 9)),
            "package_scale": build.package_scale,
            "padded_dimension": build.padded_dimension,
        }
        return BlockEncoding(
            circuit=build.circuit,
            alpha=build.alpha,
            system_qubits=build.system_qubits,
            ancilla_qubits=build.ancilla_qubits,
            method_id=self.method_id,
            variant=variant,
            input_shape=build.input_shape,
            exact=exact,
            error_bound=None,
            parameters=tuple(sorted(parameters.items())),
            warnings=(
                "FABLE block error is measured numerically; no rigorous "
                "analytic bound is provided.",
            ),
            construction_seconds=build.construction_seconds,
            implementation_version=f"fable-circuits {build.package_version}",
            prior_art=self.prior_art,
        )


register_builder(D2Builder())
register_builder(FableBuilder())

__all__ = ["D2Builder", "FableBuilder"]
