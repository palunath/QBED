"""Reproducible local comparison of compatible QBED encoding methods."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from qbed.desktop.build_service import available_methods, build_block_encoding
from qbed.desktop.settings_page import DesktopSettings
from qbed.desktop.qt_support import Worker


class BenchmarkLabPage(QWidget):
    def __init__(self, matrix_provider, settings_provider) -> None:
        super().__init__()
        self.matrix_provider = matrix_provider
        self.settings_provider = settings_provider
        self._worker: Worker | None = None
        self._rows: list[dict[str, object]] = []
        root = QVBoxLayout(self)
        title = QLabel("Benchmark Lab")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        root.addWidget(
            QLabel(
                "Methods use the same target matrix, verification tolerance, and "
                "transpilation settings. Metrics are logical circuit measurements, "
                "not hardware-cost predictions or a universal ranking."
            )
        )
        actions = QHBoxLayout()
        self.run_button = QPushButton("Compare compatible methods")
        self.run_button.setObjectName("primaryButton")
        self.run_button.clicked.connect(self._run)
        self.export_json_button = QPushButton("Export JSON")
        self.export_json_button.clicked.connect(self._export_json)
        self.export_csv_button = QPushButton("Export CSV")
        self.export_csv_button.clicked.connect(self._export_csv)
        actions.addWidget(self.run_button)
        actions.addWidget(self.export_json_button)
        actions.addWidget(self.export_csv_button)
        actions.addStretch(1)
        root.addLayout(actions)
        self.status = QLabel("No comparison has been run.")
        root.addWidget(self.status)
        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels(
            [
                "Method",
                "Status",
                "Alpha",
                "Qubits",
                "Ancillas",
                "2-qubit gates (after)",
                "Depth (after)",
                "Absolute block error",
                "Transpile time (s)",
            ]
        )
        self.table.horizontalHeader().setStretchLastSection(True)
        root.addWidget(self.table, 1)
        self.figure = Figure(figsize=(8, 3.2))
        self.canvas = FigureCanvasQTAgg(self.figure)
        root.addWidget(self.canvas)

    def _run(self) -> None:
        try:
            matrix = self.matrix_provider()
            settings: DesktopSettings = self.settings_provider()
        except (TypeError, ValueError) as error:
            QMessageBox.warning(self, "Benchmark Lab", str(error))
            return
        self.run_button.setEnabled(False)
        self.status.setText("Running compatible local candidates…")

        def task():
            rows = []
            for choice in available_methods(
                matrix, max_dense_qubits=settings.max_dense_qubits
            ):
                if not choice.applicable:
                    rows.append(
                        {
                            "method_id": choice.method_id,
                            "status": "incompatible",
                            "reason": choice.reason,
                        }
                    )
                    continue
                try:
                    result = build_block_encoding(
                        matrix,
                        choice.method_id,
                        benchmark_config=settings.benchmark,
                        verification_tolerance=settings.verification_tolerance,
                        max_dense_qubits=settings.max_dense_qubits,
                    )
                except Exception as error:
                    rows.append(
                        {
                            "method_id": choice.method_id,
                            "status": "failed",
                            "reason": f"{type(error).__name__}: {error}",
                        }
                    )
                    continue
                rows.append(
                    {
                        "method_id": choice.method_id,
                        "status": result.status,
                        "alpha": result.encoding.alpha,
                        "qubits": result.encoding.num_qubits,
                        "ancillas": len(result.encoding.ancilla_qubits),
                        "two_qubit_gates": result.transpiled_metrics.two_qubit_gates,
                        "depth": result.transpiled_metrics.depth,
                        "block_error_abs": (
                            result.transpiled_verification.block_error
                        ),
                        "transpilation_seconds": result.transpilation_seconds,
                        "construction_seconds": result.construction_seconds,
                        "exact_metadata": result.encoding.exact,
                        "error_bound_abs": result.encoding.error_bound,
                        "gate_counts": result.transpiled_metrics.gate_counts,
                        "basis_gates": result.benchmark_config.basis_gates,
                        "optimization_level": (
                            result.benchmark_config.optimization_level
                        ),
                        "seed_transpiler": result.benchmark_config.seed_transpiler,
                    }
                )
            return rows

        self._worker = Worker(task)
        self._worker.signals.finished.connect(self._finished)
        self._worker.signals.failed.connect(self._failed)
        from PySide6.QtCore import QThreadPool

        QThreadPool.globalInstance().start(self._worker)

    def _finished(self, result: object) -> None:
        self._rows = result
        self.run_button.setEnabled(True)
        self.table.setRowCount(len(self._rows))
        for row_index, row in enumerate(self._rows):
            values = (
                row["method_id"],
                row["status"],
                row.get("alpha", "—"),
                row.get("qubits", "—"),
                row.get("ancillas", "—"),
                row.get("two_qubit_gates", "—"),
                row.get("depth", "—"),
                row.get("block_error_abs", row.get("reason", "—")),
                row.get("transpilation_seconds", "—"),
            )
            for column, value in enumerate(values):
                self.table.setItem(row_index, column, QTableWidgetItem(str(value)))
        self.table.resizeColumnsToContents()
        successful = sum(
            row["status"] == "verified_within_tolerance" for row in self._rows
        )
        self.status.setText(
            f"{len(self._rows)} methods assessed; {successful} passed numerical "
            "verification. Inspect errors and costs together."
        )
        self._update_plot()

    def _failed(self, error: object) -> None:
        self.run_button.setEnabled(True)
        self.status.setText(f"Comparison failed: {error}")
        QMessageBox.warning(self, "Benchmark Lab", str(error))

    def _update_plot(self) -> None:
        self.figure.clear()
        axes = self.figure.subplots(1, 2)
        names = [str(row["method_id"]) for row in self._rows if "qubits" in row]
        successful_rows = [row for row in self._rows if "qubits" in row]
        axes[0].bar(
            names,
            [int(row["two_qubit_gates"]) for row in successful_rows],
            color="#3c91e6",
        )
        axes[0].set_title("Transpiled two-qubit gates")
        axes[0].tick_params(axis="x", rotation=25)
        axes[1].bar(
            names,
            [
                float(row["block_error_abs"] or 0.0)
                for row in successful_rows
            ],
            color="#e8913c",
        )
        axes[1].set_title("Measured absolute block error")
        axes[1].tick_params(axis="x", rotation=25)
        self.figure.tight_layout()
        self.canvas.draw()

    def _export_json(self) -> None:
        if not self._rows:
            QMessageBox.information(self, "Export", "Run a comparison first.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export benchmark JSON", "qbed-benchmark.json", "JSON (*.json)"
        )
        if not filename:
            return
        try:
            Path(filename).write_text(
                json.dumps(self._rows, indent=2, ensure_ascii=False, default=list),
                encoding="utf-8",
            )
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Benchmark export", str(error))

    def _export_csv(self) -> None:
        if not self._rows:
            QMessageBox.information(self, "Export", "Run a comparison first.")
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Export benchmark CSV", "qbed-benchmark.csv", "CSV (*.csv)"
        )
        if not filename:
            return
        keys = sorted({key for row in self._rows for key in row})
        try:
            with open(filename, "w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=keys)
                writer.writeheader()
                writer.writerows(self._rows)
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Benchmark export", str(error))


__all__ = ["BenchmarkLabPage"]
