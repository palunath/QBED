import zipfile
from io import BytesIO

import numpy as np
import pytest
from qiskit.quantum_info import Operator

from qbed.benchmarker import BenchmarkConfig, benchmark_d2
from qbed.experiments import ExperimentStore


def test_experiment_round_trip_export_and_reproduction(tmp_path):
    matrix = np.diag([0.75 + 0.1j, -0.5, 0.0])
    run = benchmark_d2(
        matrix,
        mode="approximate",
        tolerance=1e-8,
        rotation_tolerance=1e-5,
        config=BenchmarkConfig(seed_transpiler=11),
    )
    store = ExperimentStore(tmp_path / "experiments")

    record = store.save(
        matrix,
        run,
        mode="approximate",
        tolerance=1e-8,
        rotation_tolerance=1e-5,
    )
    loaded = store.load(record.experiment_id)
    reproduced = store.reproduce(record.experiment_id)
    archive_path = store.export(record.experiment_id, tmp_path / "export.zip")
    download_bytes = store.export_bytes(record.experiment_id)

    assert record.matrix_shape == (3, 3)
    assert record.library_versions["qiskit"]
    assert np.array_equal(loaded.arrays["input_matrix"], matrix)
    assert np.allclose(
        Operator(loaded.circuit).data, Operator(run.circuit).data
    )
    assert np.allclose(
        Operator(loaded.transpiled_circuit).data,
        Operator(run.transpiled_circuit).data,
    )
    assert reproduced.metrics.source_gate_counts == run.metrics.source_gate_counts
    assert reproduced.metrics.transpiled_gate_counts == run.metrics.transpiled_gate_counts
    assert store.list_experiments()[0].experiment_id == record.experiment_id
    with zipfile.ZipFile(archive_path) as archive:
        assert set(archive.namelist()) == {
            "metadata.json",
            "matrices.npz",
            "circuit.qpy",
            "transpiled_circuit.qpy",
        }
    with zipfile.ZipFile(BytesIO(download_bytes)) as archive:
        assert "metadata.json" in archive.namelist()


def test_experiment_store_rejects_path_traversal_identifier(tmp_path):
    store = ExperimentStore(tmp_path / "experiments")

    with pytest.raises(ValueError, match="identifier"):
        store.load("../outside")
