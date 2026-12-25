"""Block Encoding Lab for existing QBED builders and E8 transformations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from qbed.desktop.build_service import (
    DesktopBuildResult,
    DesktopMethodChoice,
    available_methods,
    build_block_encoding,
)
from qbed.desktop.settings_page import DesktopSettings
from qbed.desktop.storage import DesktopExperimentStore
from qbed.desktop.qt_support import Worker
from qbed.web.matrix_input import parse_matrix_text


class BlockLabPage(QWidget):
    result_ready = Signal(object)
    experiments_changed = Signal()

    def __init__(
        self,
        matrix_provider,
        settings_provider,
        store: DesktopExperimentStore,
    ) -> None:
        super().__init__()
        self.matrix_provider = matrix_provider
        self.settings_provider = settings_provider
        self.store = store
        self._worker: Worker | None = None
        self._result: DesktopBuildResult | None = None
        self._matrix = np.eye(2, dtype=np.complex128)
        self._choices: dict[str, DesktopMethodChoice] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        title = QLabel("Block Encoding Lab")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        self.target_summary = QLabel("Target matrix: 2×2 identity.")
        root.addWidget(self.target_summary)
        form = QFormLayout()
        self.method = QComboBox()
        self.method.currentIndexChanged.connect(self._method_changed)
        self.mode = QComboBox()
        self.mode.addItem("Exact", "exact")
        self.mode.addItem("Approximate (D2/E8)", "approximate")
        self.mode.currentIndexChanged.connect(self._refresh_compatibility)
        self.d2_tolerance = QDoubleSpinBox()
        self.d2_tolerance.setDecimals(12)
        self.d2_tolerance.setRange(0.0, 1.0)
        self.d2_tolerance.setValue(0.0)
        self.rotation_tolerance = QDoubleSpinBox()
        self.rotation_tolerance.setDecimals(12)
        self.rotation_tolerance.setRange(0.0, 3.141592653589793)
        self.rotation_tolerance.setValue(0.0)
        self.source_method = QComboBox()
        self.source_method.addItem("SVD dilation", "svd_dilation")
        self.source_method.addItem("D2 diagonal", "d2_diagonal")
        self.source_method.addItem("FABLE (optional)", "fable")
        self.left_matrix = QPlainTextEdit("1, 0\n0, 1")
        self.left_matrix.setMaximumHeight(90)
        self.right_matrix = QPlainTextEdit("1, 0\n0, 1")
        self.right_matrix.setMaximumHeight(90)
        form.addRow("Builder", self.method)
        form.addRow("D2 diagonal mode", self.mode)
        form.addRow("D2 entry tolerance", self.d2_tolerance)
        form.addRow("D2 rotation tolerance (radians)", self.rotation_tolerance)
        form.addRow("E8.1 source builder", self.source_method)
        form.addRow("E8.1 left unitary L", self.left_matrix)
        form.addRow("E8.1 right unitary R", self.right_matrix)
        root.addLayout(form)
        self.method_status = QLabel()
        self.method_status.setWordWrap(True)
        root.addWidget(self.method_status)
        self.d2_tolerance.setEnabled(False)
        self.rotation_tolerance.setEnabled(False)
        self.mode.setEnabled(False)
        self.source_method.setEnabled(False)
        self.left_matrix.setEnabled(False)
        self.right_matrix.setEnabled(False)

        actions = QHBoxLayout()
        self.build_button = QPushButton("Build and independently verify")
        self.build_button.setObjectName("primaryButton")
        self.build_button.clicked.connect(self._build)
        self.save_button = QPushButton("Save experiment")
        self.save_button.setEnabled(False)
        self.save_button.clicked.connect(self._save)
        actions.addWidget(self.build_button)
        actions.addWidget(self.save_button)
        actions.addStretch(1)
        root.addLayout(actions)
        self.status = QLabel("Select a compatible method to begin.")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        root.addStretch(1)
        self.refresh_matrix()

    def refresh_matrix(self, *_args) -> None:
        try:
            self._matrix = np.asarray(self.matrix_provider(), dtype=np.complex128)
            self._choices = {
                choice.method_id: choice for choice in available_methods(self._matrix)
            }
            self.target_summary.setText(
                f"Target matrix: {self._matrix.shape[0]}×{self._matrix.shape[1]} · "
                f"selected from Matrix Lab."
            )
            current_id = self.method.currentData()
            self.method.blockSignals(True)
            self.method.clear()
            for method_id, choice in self._choices.items():
                label = f"{choice.name} — {'available' if choice.applicable else 'not compatible'}"
                self.method.addItem(label, method_id)
            self.method.addItem("Unitary transformations (E8.1)", "unitary_transform")
            index = self.method.findData(current_id)
            self.method.setCurrentIndex(index if index >= 0 else 0)
            self.method.blockSignals(False)
            self._method_changed()
        except (TypeError, ValueError, FloatingPointError) as error:
            self._matrix = np.empty((0, 0), dtype=np.complex128)
            self.target_summary.setText("Target matrix is not ready for encoding.")
            self.method_status.setText(str(error))
            self.build_button.setEnabled(False)

    def _method_changed(self, *_args) -> None:
        method_id = self.method.currentData()
        is_d2 = method_id == "d2_diagonal"
        is_e8 = method_id in ("circulant_fourier", "unitary_transform")
        self.mode.setEnabled(is_d2 or method_id == "circulant_fourier")
        self.d2_tolerance.setEnabled(
            is_d2 and self.mode.currentData() == "approximate"
        )
        self.rotation_tolerance.setEnabled(
            is_d2 and self.mode.currentData() == "approximate"
        )
        self.source_method.setEnabled(method_id == "unitary_transform")
        self.left_matrix.setEnabled(method_id == "unitary_transform")
        self.right_matrix.setEnabled(method_id == "unitary_transform")
        if is_e8:
            self.mode.setCurrentIndex(0)
        self._refresh_compatibility()

    def _refresh_compatibility(self, *_args) -> None:
        method_id = self.method.currentData()
        if method_id == "unitary_transform":
            self.method_status.setText(
                "E8.1 requires square L and R matrices that pass QBED's numerical "
                "unitarity check and satisfy A′ = L† A R within the configured "
                "tolerance. Numerical checks are not proofs."
            )
            self.build_button.setEnabled(self._matrix.size > 0)
            return
        if method_id == "d2_diagonal" and self.mode.currentData() == "approximate":
            if self._matrix.ndim != 2 or self._matrix.shape[0] != self._matrix.shape[1]:
                compatible, reason = False, "D2 requires a square matrix."
            else:
                off_diagonal = self._matrix.copy()
                np.fill_diagonal(off_diagonal, 0.0)
                compatible = bool(
                    np.all(
                        np.hypot(off_diagonal.real, off_diagonal.imag)
                        <= self.d2_tolerance.value()
                    )
                )
                reason = (
                    "D2 approximate mode accepts this matrix."
                    if compatible
                    else "Off-diagonal entries exceed the selected tolerance."
                )
        else:
            choice = self._choices.get(str(method_id))
            compatible = bool(choice and choice.applicable)
            reason = choice.reason if choice else "No compatible registered method."
        self.method_status.setText(reason)
        self.d2_tolerance.setEnabled(
            method_id == "d2_diagonal"
            and self.mode.currentData() == "approximate"
        )
        self.rotation_tolerance.setEnabled(
            method_id == "d2_diagonal"
            and self.mode.currentData() == "approximate"
        )
        self.build_button.setEnabled(compatible)

    def _build(self) -> None:
        method_id = str(self.method.currentData())
        settings: DesktopSettings = self.settings_provider()
        options: dict[str, object] = {}
        if method_id == "unitary_transform":
            try:
                left = parse_matrix_text(self.left_matrix.toPlainText())
                right = parse_matrix_text(self.right_matrix.toPlainText())
            except (TypeError, ValueError) as error:
                QMessageBox.warning(self, "E8.1 input", str(error))
                return
            options.update(
                left=left,
                right=right,
                source_method_id=str(self.source_method.currentData()),
            )
        self.build_button.setEnabled(False)
        self.save_button.setEnabled(False)
        self.status.setText("Building and independently verifying circuits locally…")
        matrix = self._matrix.copy()

        def task():
            return build_block_encoding(
                matrix,
                method_id,
                benchmark_config=settings.benchmark,
                verification_tolerance=settings.verification_tolerance,
                max_dense_qubits=settings.max_dense_qubits,
                d2_mode=str(self.mode.currentData()),
                d2_tolerance=self.d2_tolerance.value(),
                d2_rotation_tolerance=self.rotation_tolerance.value(),
                **options,
            )

        self._worker = Worker(task)
        self._worker.signals.finished.connect(self._build_finished)
        self._worker.signals.failed.connect(self._build_failed)
        from PySide6.QtCore import QThreadPool

        QThreadPool.globalInstance().start(self._worker)

    def _build_finished(self, value: object) -> None:
        result = value
        self._result = result
        self.build_button.setEnabled(True)
        self.save_button.setEnabled(True)
        self.status.setText(
            f"{result.status} · alpha={result.encoding.alpha:.10g} · "
            f"source error={result.source_verification.block_error} · "
            f"transpiled error={result.transpiled_verification.block_error}. "
            "Errors are absolute matrix-unit measurements."
        )
        self.result_ready.emit(result)

    def _build_failed(self, error: object) -> None:
        self.build_button.setEnabled(True)
        self.save_button.setEnabled(False)
        self.status.setText("Construction or verification failed.")
        QMessageBox.warning(self, "Block encoding", str(error))

    def _save(self) -> None:
        if self._result is None:
            QMessageBox.information(self, "Save experiment", "No build is available.")
            return
        try:
            metadata = self.store.save(
                self._matrix,
                self._matrix,
                self._result,
                operation="Block encoding",
            )
        except (OSError, TypeError, ValueError) as error:
            QMessageBox.warning(self, "Save experiment", str(error))
            return
        self.status.setText(
            f"Saved locally as {metadata['experiment_id']} in {self.store.root}."
        )
        self.experiments_changed.emit()


__all__ = ["BlockLabPage"]
