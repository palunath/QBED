"""Append-only local persistence for method-comparison experiments."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from io import BytesIO
import json
import os
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from typing import Any
import uuid
import zipfile

import numpy as np
from qiskit import QuantumCircuit, qpy

from qbed.benchmarker.comparison import ComparisonRun, pareto_front


_COMPARISON_ID = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class ComparisonMetadata:
    """Portable description of matrix, environment, methods, and measured results."""

    comparison_id: str
    created_at: str
    name: str
    matrix_shape: tuple[int, int]
    provenance: dict[str, Any]
    config: dict[str, Any]
    library_versions: dict[str, str]
    assessments: tuple[dict[str, Any], ...]
    benchmarks: tuple[dict[str, Any], ...]
    pareto_objectives: tuple[str, ...]
    pareto_method_ids: tuple[str, ...]
    artifacts: dict[str, Any]


@dataclass(frozen=True)
class LoadedComparison:
    """A comparison reloaded from metadata, matrix, and QPY circuits."""

    metadata: ComparisonMetadata
    matrix: np.ndarray
    circuits: dict[str, tuple[QuantumCircuit, QuantumCircuit]]


def _jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Value of type {type(value).__name__} is not JSON serializable.")


def _metadata_from_dict(payload: dict[str, Any]) -> ComparisonMetadata:
    return ComparisonMetadata(
        comparison_id=str(payload["comparison_id"]),
        created_at=str(payload["created_at"]),
        name=str(payload["name"]),
        matrix_shape=tuple(int(value) for value in payload["matrix_shape"]),
        provenance=dict(payload["provenance"]),
        config=dict(payload["config"]),
        library_versions=dict(payload["library_versions"]),
        assessments=tuple(dict(value) for value in payload["assessments"]),
        benchmarks=tuple(dict(value) for value in payload["benchmarks"]),
        pareto_objectives=tuple(str(value) for value in payload["pareto_objectives"]),
        pareto_method_ids=tuple(str(value) for value in payload["pareto_method_ids"]),
        artifacts=dict(payload["artifacts"]),
    )


def _safe_filename(value: object) -> str:
    filename = str(value)
    if not filename or Path(filename).name != filename or filename in (".", ".."):
        raise ValueError("Comparison metadata contains an invalid artifact path.")
    return filename


class ComparisonStore:
    """Save comparisons without mutating or removing any existing experiment."""

    def __init__(self, root: str | Path = "results/comparisons") -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        run: ComparisonRun,
        *,
        name: str = "Method comparison",
        provenance: dict[str, Any] | None = None,
        pareto_objectives: tuple[str, ...] = (
            "transpiled_size",
            "transpiled_depth",
            "transpiled_two_qubit_gate_count",
            "transpiled_verification_error",
        ),
    ) -> ComparisonMetadata:
        if not isinstance(name, str) or not name.strip():
            raise ValueError("A comparison name must not be empty.")
        values = np.asarray(run.matrix, dtype=np.complex128)
        if values.ndim != 2 or values.shape[0] == 0 or values.shape[0] != values.shape[1]:
            raise ValueError("Only non-empty square matrices can be stored.")
        if not np.all(np.isfinite(values)):
            raise ValueError("The matrix must contain finite values.")
        pareto_ids = tuple(
            item.method_id
            for item in pareto_front(
                run.benchmarks,
                objectives=pareto_objectives,
            )
        )
        comparison_id = uuid.uuid4().hex
        artifact_paths: dict[str, Any] = {"matrix": "matrix.npz", "circuits": {}}
        for benchmark in run.benchmarks:
            artifact_paths["circuits"][benchmark.method_id] = {
                "source": f"{benchmark.method_id}_source.qpy",
                "transpiled": f"{benchmark.method_id}_transpiled.qpy",
            }
        metadata = ComparisonMetadata(
            comparison_id=comparison_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            name=name.strip(),
            matrix_shape=(int(values.shape[0]), int(values.shape[1])),
            provenance=_jsonable(provenance or {}),
            config=run.to_dict()["config"],
            library_versions=dict(run.library_versions),
            assessments=tuple(item.to_dict() for item in run.assessments),
            benchmarks=tuple(item.to_dict() for item in run.benchmarks),
            pareto_objectives=tuple(pareto_objectives),
            pareto_method_ids=pareto_ids,
            artifacts=artifact_paths,
        )
        with TemporaryDirectory(prefix=".qbed-comparison-", dir=self.root) as temporary:
            temporary_path = Path(temporary)
            np.savez_compressed(temporary_path / "matrix.npz", input_matrix=values)
            for benchmark in run.benchmarks:
                paths = artifact_paths["circuits"][benchmark.method_id]
                with (temporary_path / paths["source"]).open("wb") as stream:
                    qpy.dump(benchmark.source_circuit, stream)
                with (temporary_path / paths["transpiled"]).open("wb") as stream:
                    qpy.dump(benchmark.transpiled_circuit, stream)
            with (temporary_path / "metadata.json").open(
                "w", encoding="utf-8", newline="\n"
            ) as stream:
                json.dump(
                    _jsonable(metadata.__dict__),
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")
            os.replace(temporary_path, self.root / comparison_id)
        return metadata

    def list_comparisons(self) -> tuple[ComparisonMetadata, ...]:
        records = []
        for child in self.root.iterdir():
            if not child.is_dir() or not _COMPARISON_ID.fullmatch(child.name):
                continue
            with (child / "metadata.json").open("r", encoding="utf-8") as stream:
                records.append(_metadata_from_dict(json.load(stream)))
        return tuple(sorted(records, key=lambda item: item.created_at, reverse=True))

    def load(self, comparison_id: str) -> LoadedComparison:
        directory = self._comparison_directory(comparison_id)
        with (directory / "metadata.json").open("r", encoding="utf-8") as stream:
            metadata = _metadata_from_dict(json.load(stream))
        matrix_filename = _safe_filename(metadata.artifacts["matrix"])
        with np.load(directory / matrix_filename, allow_pickle=False) as archive:
            matrix = archive["input_matrix"].copy()
        circuits = {}
        for method_id, paths in metadata.artifacts["circuits"].items():
            source_filename = _safe_filename(paths["source"])
            transpiled_filename = _safe_filename(paths["transpiled"])
            with (directory / source_filename).open("rb") as stream:
                source = qpy.load(stream)[0]
            with (directory / transpiled_filename).open("rb") as stream:
                transpiled = qpy.load(stream)[0]
            circuits[method_id] = (source, transpiled)
        return LoadedComparison(metadata=metadata, matrix=matrix, circuits=circuits)

    def export_bytes(self, comparison_id: str) -> bytes:
        directory = self._comparison_directory(comparison_id)
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(directory.iterdir()):
                if path.is_file():
                    archive.write(path, arcname=path.name)
        return buffer.getvalue()

    def _comparison_directory(self, comparison_id: str) -> Path:
        if not _COMPARISON_ID.fullmatch(comparison_id):
            raise ValueError("Invalid comparison identifier.")
        directory = self.root / comparison_id
        if not directory.is_dir():
            raise FileNotFoundError(f"Comparison {comparison_id} was not found.")
        return directory


__all__ = ["ComparisonMetadata", "ComparisonStore", "LoadedComparison"]
