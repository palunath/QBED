"""Local, reproducible storage for QBED experiments."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import importlib.metadata
from io import BytesIO
import json
import os
from pathlib import Path
import platform
import re
from tempfile import TemporaryDirectory
from typing import Any
import uuid
import zipfile

import numpy as np
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit, qpy

from qbed.benchmarker import BenchmarkConfig, BenchmarkRun, benchmark_d2


_EXPERIMENT_ID = re.compile(r"^[0-9a-f]{32}$")


@dataclass(frozen=True)
class ExperimentMetadata:
    """Portable, JSON-safe experiment summary."""

    experiment_id: str
    created_at: str
    method: str
    mode: str
    alpha: float
    matrix_shape: tuple[int, int]
    parameters: dict[str, Any]
    library_versions: dict[str, str]
    approximation_report: dict[str, Any]
    verification: dict[str, Any]
    transpiled_verification: dict[str, Any]
    benchmark: dict[str, Any]
    warnings: tuple[str, ...]
    artifacts: dict[str, str]


@dataclass(frozen=True)
class LoadedExperiment:
    """An experiment reloaded from local JSON, NPZ, and QPY artifacts."""

    metadata: ExperimentMetadata
    arrays: dict[str, np.ndarray]
    circuit: QuantumCircuit
    transpiled_circuit: QuantumCircuit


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


def _verification_summary(report: Any) -> dict[str, Any]:
    return {
        "status": report.status,
        "unitarity_error": report.unitarity_error,
        "block_error": report.block_error,
        "relative_error": report.relative_error,
        "tolerance": report.tolerance,
        "theoretical_error_bound": report.theoretical_error_bound,
        "theoretical_bound_covers_error": report.theoretical_bound_covers_error,
        "warnings": list(report.warnings),
    }


def _library_versions() -> dict[str, str]:
    versions = {"python": platform.python_version()}
    for package in ("numpy", "scipy", "qiskit", "qiskit-aer", "streamlit", "plotly"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = "not-installed"
    return versions


def _metadata_from_dict(payload: dict[str, Any]) -> ExperimentMetadata:
    return ExperimentMetadata(
        experiment_id=str(payload["experiment_id"]),
        created_at=str(payload["created_at"]),
        method=str(payload["method"]),
        mode=str(payload["mode"]),
        alpha=float(payload["alpha"]),
        matrix_shape=tuple(int(value) for value in payload["matrix_shape"]),
        parameters=dict(payload["parameters"]),
        library_versions=dict(payload["library_versions"]),
        approximation_report=dict(payload["approximation_report"]),
        verification=dict(payload["verification"]),
        transpiled_verification=dict(payload["transpiled_verification"]),
        benchmark=dict(payload["benchmark"]),
        warnings=tuple(str(value) for value in payload["warnings"]),
        artifacts=dict(payload["artifacts"]),
    )


class ExperimentStore:
    """Persist local experiments as metadata JSON, arrays NPZ, and circuits QPY."""

    def __init__(self, root: str | Path = "results/experiments") -> None:
        self.root = Path(root).expanduser().resolve()
        self.root.mkdir(parents=True, exist_ok=True)

    def save(
        self,
        matrix: ArrayLike,
        run: BenchmarkRun,
        *,
        mode: str,
        tolerance: float,
        rotation_tolerance: float,
    ) -> ExperimentMetadata:
        values = np.asarray(matrix, dtype=np.complex128)
        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ValueError("Only non-empty square matrices can be stored.")
        if values.shape[0] == 0 or not np.all(np.isfinite(values)):
            raise ValueError("The matrix must be non-empty and finite.")
        experiment_id = uuid.uuid4().hex
        directory_name = experiment_id
        approximation = asdict(run.approximation_report)
        warnings = tuple(
            dict.fromkeys(
                (
                    *run.approximation_report.numerical_warnings,
                    *run.verification.warnings,
                    *run.transpiled_verification.warnings,
                )
            )
        )
        metadata = ExperimentMetadata(
            experiment_id=experiment_id,
            created_at=datetime.now(timezone.utc).isoformat(),
            method="D2",
            mode=mode,
            alpha=float(run.alpha),
            matrix_shape=(int(values.shape[0]), int(values.shape[1])),
            parameters={
                "tolerance": float(tolerance),
                "rotation_tolerance": float(rotation_tolerance),
                "seed_transpiler": run.metrics.seed_transpiler,
                "optimization_level": run.metrics.optimization_level,
                "basis_gates": list(run.metrics.basis_gates),
                "verification_tolerance": run.verification.tolerance,
            },
            library_versions=_library_versions(),
            approximation_report=_jsonable(approximation),
            verification=_verification_summary(run.verification),
            transpiled_verification=_verification_summary(
                run.transpiled_verification
            ),
            benchmark=_jsonable(run.metrics.to_dict()),
            warnings=warnings,
            artifacts={
                "matrices": "matrices.npz",
                "circuit": "circuit.qpy",
                "transpiled_circuit": "transpiled_circuit.qpy",
            },
        )
        arrays: dict[str, np.ndarray] = {"input_matrix": values}
        for name, value in (
            ("block", run.verification.block),
            ("reconstructed_matrix", run.verification.reconstructed_matrix),
            ("difference_matrix", run.verification.difference_matrix),
        ):
            if value is not None:
                arrays[name] = value
        temp_prefix = ".qbed-experiment-"
        with TemporaryDirectory(prefix=temp_prefix, dir=self.root) as temporary:
            temp_path = Path(temporary)
            np.savez_compressed(temp_path / "matrices.npz", **arrays)
            with (temp_path / "circuit.qpy").open("wb") as stream:
                qpy.dump(run.circuit, stream)
            with (temp_path / "transpiled_circuit.qpy").open("wb") as stream:
                qpy.dump(run.transpiled_circuit, stream)
            with (temp_path / "metadata.json").open(
                "w", encoding="utf-8", newline="\n"
            ) as stream:
                json.dump(
                    _jsonable(asdict(metadata)),
                    stream,
                    ensure_ascii=False,
                    indent=2,
                    allow_nan=False,
                )
                stream.write("\n")
            os.replace(temp_path, self.root / directory_name)
        return metadata

    def list_experiments(self) -> tuple[ExperimentMetadata, ...]:
        records: list[ExperimentMetadata] = []
        for child in self.root.iterdir():
            if not child.is_dir() or not _EXPERIMENT_ID.fullmatch(child.name):
                continue
            metadata_path = child / "metadata.json"
            with metadata_path.open("r", encoding="utf-8") as stream:
                records.append(_metadata_from_dict(json.load(stream)))
        return tuple(sorted(records, key=lambda item: item.created_at, reverse=True))

    def load(self, experiment_id: str) -> LoadedExperiment:
        directory = self._experiment_directory(experiment_id)
        with (directory / "metadata.json").open("r", encoding="utf-8") as stream:
            metadata = _metadata_from_dict(json.load(stream))
        with np.load(directory / metadata.artifacts["matrices"], allow_pickle=False) as archive:
            arrays = {name: archive[name].copy() for name in archive.files}
        with (directory / metadata.artifacts["circuit"]).open("rb") as stream:
            circuit = qpy.load(stream)[0]
        with (directory / metadata.artifacts["transpiled_circuit"]).open(
            "rb"
        ) as stream:
            transpiled_circuit = qpy.load(stream)[0]
        return LoadedExperiment(
            metadata=metadata,
            arrays=arrays,
            circuit=circuit,
            transpiled_circuit=transpiled_circuit,
        )

    def export(self, experiment_id: str, destination: str | Path) -> Path:
        directory = self._experiment_directory(experiment_id)
        target = Path(destination).expanduser().resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            self._write_archive(archive, directory)
        return target

    def export_bytes(self, experiment_id: str) -> bytes:
        directory = self._experiment_directory(experiment_id)
        buffer = BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            self._write_archive(archive, directory)
        return buffer.getvalue()

    def reproduce(self, experiment_id: str) -> BenchmarkRun:
        loaded = self.load(experiment_id)
        parameters = loaded.metadata.parameters
        config = BenchmarkConfig(
            seed_transpiler=int(parameters["seed_transpiler"]),
            optimization_level=int(parameters["optimization_level"]),
            basis_gates=tuple(parameters["basis_gates"]),
        )
        return benchmark_d2(
            loaded.arrays["input_matrix"],
            mode=loaded.metadata.mode,
            tolerance=float(parameters["tolerance"]),
            rotation_tolerance=float(parameters["rotation_tolerance"]),
            config=config,
            verification_tolerance=float(parameters["verification_tolerance"]),
        )

    def _experiment_directory(self, experiment_id: str) -> Path:
        if not _EXPERIMENT_ID.fullmatch(experiment_id):
            raise ValueError("Invalid experiment identifier.")
        directory = self.root / experiment_id
        if not directory.is_dir():
            raise FileNotFoundError(f"Experiment {experiment_id} was not found.")
        return directory

    @staticmethod
    def _write_archive(archive: zipfile.ZipFile, directory: Path) -> None:
        for name in (
            "metadata.json",
            "matrices.npz",
            "circuit.qpy",
            "transpiled_circuit.qpy",
        ):
            archive.write(directory / name, arcname=name)


__all__ = ["ExperimentMetadata", "ExperimentStore", "LoadedExperiment"]
