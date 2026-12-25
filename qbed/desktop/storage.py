"""Portable local storage for desktop matrix/build experiments."""

from __future__ import annotations

from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
import shutil
from tempfile import TemporaryDirectory
from typing import Any
import uuid
import zipfile

import numpy as np
from qiskit import QuantumCircuit, qpy

from qbed.desktop.build_service import DesktopBuildResult


_EXPERIMENT_ID = re.compile(r"^[0-9a-f]{32}$")


def _default_root() -> Path:
    local_app_data = os.environ.get("LOCALAPPDATA")
    if local_app_data:
        return Path(local_app_data) / "QBED" / "experiments"
    data_home = os.environ.get("XDG_DATA_HOME")
    if data_home:
        return Path(data_home) / "qbed" / "experiments"
    return Path.home() / ".local" / "share" / "qbed" / "experiments"


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, complex):
        return {"__complex__": [float(value.real), float(value.imag)]}
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Cannot serialize desktop experiment value {type(value).__name__}.")


def _verification_summary(report: Any) -> dict[str, object]:
    return {
        "status": report.status,
        "unitarity_error": report.unitarity_error,
        "block_error_abs": report.block_error,
        "relative_error": report.relative_error,
        "tolerance": report.tolerance,
        "alpha": report.alpha,
        "theoretical_error_bound_abs": report.theoretical_error_bound,
        "theoretical_bound_covers_error": report.theoretical_bound_covers_error,
        "warnings": list(report.warnings),
    }


def _read_circuits(payload: bytes) -> QuantumCircuit:
    circuits = qpy.load(BytesIO(payload))
    if len(circuits) != 1:
        raise ValueError("A saved circuit artifact must contain exactly one circuit.")
    return circuits[0]


class DesktopExperimentStore:
    """Store JSON metadata, NPZ matrices, and QPY source/transpiled circuits."""

    def __init__(self, root: str | Path | None = None) -> None:
        self.root = Path(root).expanduser().resolve() if root else _default_root().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def _directory(self, experiment_id: str) -> Path:
        if not _EXPERIMENT_ID.fullmatch(experiment_id):
            raise ValueError("Invalid desktop experiment identifier.")
        directory = (self.root / experiment_id).resolve()
        if directory.parent != self.root:
            raise ValueError("Experiment path escapes the local storage directory.")
        return directory

    def save(
        self,
        input_matrix: np.ndarray,
        result_matrix: np.ndarray,
        result: DesktopBuildResult,
        *,
        operation: str = "Block encoding",
        matrix_b: np.ndarray | None = None,
        name: str = "",
    ) -> dict[str, object]:
        identifier = uuid.uuid4().hex
        created_at = datetime.now(timezone.utc).isoformat()
        metadata: dict[str, object] = {
            "experiment_id": identifier,
            "name": name.strip() or f"{result.encoding.method_id} experiment",
            "created_at": created_at,
            "operation": operation,
            "method_id": result.encoding.method_id,
            "candidate_id": result.encoding.candidate_id,
            "matrix_shape": list(result.target_matrix.shape),
            "alpha": result.encoding.alpha,
            "exact": result.encoding.exact,
            "error_bound_abs": result.encoding.error_bound,
            "status": result.status,
            "system_qubits": list(result.encoding.system_qubits),
            "ancilla_qubits": list(result.encoding.ancilla_qubits),
            "encoding_parameters": _jsonable(result.encoding.parameters),
            "method_diagnostics": _jsonable(result.method_diagnostics),
            "source_verification": _verification_summary(result.source_verification),
            "transpiled_verification": _verification_summary(
                result.transpiled_verification
            ),
            "source_metrics": _jsonable(result.source_metrics.__dict__),
            "transpiled_metrics": _jsonable(result.transpiled_metrics.__dict__),
            "construction_seconds": result.construction_seconds,
            "transpilation_seconds": result.transpilation_seconds,
            "qiskit_version": result.qiskit_version,
            "python_version": platform.python_version(),
            "benchmark_config": {
                "seed_transpiler": result.benchmark_config.seed_transpiler,
                "optimization_level": result.benchmark_config.optimization_level,
                "basis_gates": list(result.benchmark_config.basis_gates),
            },
            "warnings": list(result.warnings),
            "artifacts": {
                "matrices": "matrices.npz",
                "circuit": "circuit.qpy",
                "transpiled_circuit": "transpiled_circuit.qpy",
            },
        }
        arrays: dict[str, np.ndarray] = {
            "input_matrix": np.asarray(input_matrix, dtype=np.complex128),
            "result_matrix": np.asarray(result_matrix, dtype=np.complex128),
            "target_matrix": np.asarray(result.target_matrix, dtype=np.complex128),
        }
        if matrix_b is not None:
            arrays["matrix_b"] = np.asarray(matrix_b, dtype=np.complex128)
        for prefix, report in (
            ("source", result.source_verification),
            ("transpiled", result.transpiled_verification),
        ):
            for suffix, values in (
                ("block", report.block),
                ("reconstructed_matrix", report.reconstructed_matrix),
                ("difference_matrix", report.difference_matrix),
            ):
                if values is not None:
                    arrays[f"{prefix}_{suffix}"] = values

        destination = self._directory(identifier)
        with TemporaryDirectory(prefix=".qbed-desktop-", dir=self.root) as temporary:
            temporary_path = Path(temporary)
            with (temporary_path / "matrices.npz").open("wb") as stream:
                np.savez_compressed(stream, **arrays)
            with (temporary_path / "circuit.qpy").open("wb") as stream:
                qpy.dump(result.encoding.circuit, stream)
            with (temporary_path / "transpiled_circuit.qpy").open("wb") as stream:
                qpy.dump(result.transpiled_circuit, stream)
            self._write_metadata(temporary_path / "metadata.json", metadata)
            os.replace(temporary_path, destination)
        return metadata

    @staticmethod
    def _write_metadata(path: Path, metadata: dict[str, object]) -> None:
        with path.open("w", encoding="utf-8", newline="\n") as stream:
            json.dump(
                _jsonable(metadata),
                stream,
                ensure_ascii=False,
                indent=2,
                allow_nan=False,
            )
            stream.write("\n")

    def list_experiments(self) -> tuple[dict[str, object], ...]:
        records: list[dict[str, object]] = []
        for child in self.root.iterdir():
            if not child.is_dir() or not _EXPERIMENT_ID.fullmatch(child.name):
                continue
            with (child / "metadata.json").open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            if metadata.get("experiment_id") != child.name:
                raise ValueError(f"Experiment metadata id does not match {child.name}.")
            records.append(metadata)
        return tuple(
            sorted(
                records,
                key=lambda record: str(record.get("created_at", "")),
                reverse=True,
            )
        )

    def load(self, experiment_id: str) -> tuple[dict[str, object], dict[str, np.ndarray], QuantumCircuit, QuantumCircuit]:
        directory = self._directory(experiment_id)
        with (directory / "metadata.json").open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        if metadata.get("experiment_id") != experiment_id:
            raise ValueError("Experiment metadata id does not match its directory.")
        with np.load(directory / "matrices.npz", allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        with (directory / "circuit.qpy").open("rb") as stream:
            circuit = _read_circuits(stream.read())
        with (directory / "transpiled_circuit.qpy").open("rb") as stream:
            transpiled_circuit = _read_circuits(stream.read())
        return metadata, arrays, circuit, transpiled_circuit

    def rename(self, experiment_id: str, name: str) -> dict[str, object]:
        normalized = name.strip()
        if not normalized:
            raise ValueError("Experiment name must not be empty.")
        directory = self._directory(experiment_id)
        with (directory / "metadata.json").open("r", encoding="utf-8") as stream:
            metadata = json.load(stream)
        metadata["name"] = normalized
        temporary = directory / ".metadata.json.tmp"
        self._write_metadata(temporary, metadata)
        os.replace(temporary, directory / "metadata.json")
        return metadata

    def delete(self, experiment_id: str) -> None:
        directory = self._directory(experiment_id)
        if not directory.is_dir():
            raise FileNotFoundError(f"Experiment {experiment_id} does not exist.")
        shutil.rmtree(directory)

    def duplicate(self, experiment_id: str, *, name: str | None = None) -> dict[str, object]:
        source = self._directory(experiment_id)
        if not source.is_dir():
            raise FileNotFoundError(f"Experiment {experiment_id} does not exist.")
        duplicate_id = uuid.uuid4().hex
        destination = self._directory(duplicate_id)
        with TemporaryDirectory(prefix=".qbed-duplicate-", dir=self.root) as temporary:
            copied = Path(temporary) / duplicate_id
            shutil.copytree(source, copied)
            metadata_path = copied / "metadata.json"
            with metadata_path.open("r", encoding="utf-8") as stream:
                metadata = json.load(stream)
            metadata["experiment_id"] = duplicate_id
            metadata["source_experiment_id"] = experiment_id
            metadata["created_at"] = datetime.now(timezone.utc).isoformat()
            metadata["name"] = name.strip() if name and name.strip() else (
                f"{metadata.get('name', 'Experiment')} copy"
            )
            self._write_metadata(metadata_path, metadata)
            os.replace(copied, destination)
        return metadata

    def export_bytes(self, experiment_id: str) -> bytes:
        directory = self._directory(experiment_id)
        if not directory.is_dir():
            raise FileNotFoundError(f"Experiment {experiment_id} does not exist.")
        output = BytesIO()
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for filename in ("metadata.json", "matrices.npz", "circuit.qpy", "transpiled_circuit.qpy"):
                archive.write(directory / filename, arcname=filename)
        return output.getvalue()

    def export_html(self, experiment_id: str) -> str:
        metadata, _, _, _ = self.load(experiment_id)
        body = json.dumps(_jsonable(metadata), ensure_ascii=False, indent=2)
        escaped = (
            body.replace("&", "&amp;")
            .replace("<", "&lt;")
            .replace(">", "&gt;")
        )
        return (
            "<!doctype html><meta charset=\"utf-8\"><title>QBED experiment</title>"
            "<h1>QBED experiment report</h1><pre>"
            + escaped
            + "</pre>"
        )


__all__ = ["DesktopExperimentStore"]
