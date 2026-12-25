"""Persistent local settings for transpilation, verification, and appearance."""

from __future__ import annotations

from dataclasses import dataclass

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from qbed.benchmarker import BenchmarkConfig


@dataclass(frozen=True)
class DesktopSettings:
    benchmark: BenchmarkConfig
    verification_tolerance: float
    max_dense_qubits: int
    theme: str


class SettingsPage(QWidget):
    settings_changed = Signal(object)

    def __init__(self, settings: QSettings) -> None:
        super().__init__()
        self.settings = settings
        layout = QVBoxLayout(self)
        title = QLabel("Settings")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        form = QFormLayout()
        self.theme = QComboBox()
        self.theme.addItems(["Dark", "Light"])
        self.basis = QLineEdit("rz,sx,x,cx")
        self.optimization = QSpinBox()
        self.optimization.setRange(0, 3)
        self.seed = QSpinBox()
        self.seed.setRange(0, 2_147_483_647)
        self.tolerance = QDoubleSpinBox()
        self.tolerance.setDecimals(14)
        self.tolerance.setRange(0.0, 1.0)
        self.tolerance.setValue(1e-10)
        self.max_qubits = QSpinBox()
        self.max_qubits.setRange(1, 9)
        self.max_qubits.setValue(9)
        form.addRow("Appearance", self.theme)
        form.addRow("Transpiler basis gates", self.basis)
        form.addRow("Optimization level (0–3)", self.optimization)
        form.addRow("Transpiler seed", self.seed)
        form.addRow("Numerical verification tolerance", self.tolerance)
        form.addRow("Dense verification qubit limit", self.max_qubits)
        layout.addLayout(form)
        explanation = QLabel(
            "These settings apply to new local builds. The dense limit is capped "
            "at QBED's supported maximum of nine qubits. Numerical tolerances are "
            "acceptance thresholds, not proofs."
        )
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self.save_button = QPushButton("Save settings")
        self.save_button.setObjectName("primaryButton")
        self.save_button.clicked.connect(self._save)
        layout.addWidget(self.save_button)
        layout.addStretch(1)
        self._load()

    def _load(self) -> None:
        self.theme.setCurrentText(str(self.settings.value("theme", "Dark")))
        self.basis.setText(str(self.settings.value("basis_gates", "rz,sx,x,cx")))
        self.optimization.setValue(int(self.settings.value("optimization_level", 0)))
        self.seed.setValue(int(self.settings.value("seed_transpiler", 0)))
        self.tolerance.setValue(
            float(self.settings.value("verification_tolerance", 1e-10))
        )
        self.max_qubits.setValue(int(self.settings.value("max_dense_qubits", 9)))

    def current(self) -> DesktopSettings:
        gates = tuple(gate.strip() for gate in self.basis.text().split(",") if gate.strip())
        return DesktopSettings(
            benchmark=BenchmarkConfig(
                seed_transpiler=self.seed.value(),
                optimization_level=self.optimization.value(),
                basis_gates=gates,
            ),
            verification_tolerance=self.tolerance.value(),
            max_dense_qubits=self.max_qubits.value(),
            theme=self.theme.currentText().lower(),
        )

    def _save(self) -> None:
        try:
            current = self.current()
        except ValueError as error:
            from PySide6.QtWidgets import QMessageBox

            QMessageBox.warning(self, "Settings", str(error))
            return
        self.settings.setValue("theme", current.theme.title())
        self.settings.setValue("basis_gates", ",".join(current.benchmark.basis_gates))
        self.settings.setValue(
            "optimization_level", current.benchmark.optimization_level
        )
        self.settings.setValue("seed_transpiler", current.benchmark.seed_transpiler)
        self.settings.setValue(
            "verification_tolerance", current.verification_tolerance
        )
        self.settings.setValue("max_dense_qubits", current.max_dense_qubits)
        self.settings.sync()
        self.settings_changed.emit(current)


def theme_stylesheet(theme: str) -> str:
    if theme == "light":
        return """
            QWidget { background: #f4f6fa; color: #172033; font-size: 10pt; }
            QMainWindow, QStackedWidget { background: #f4f6fa; }
            QFrame#sidebar { background: #e8edf5; }
            QLabel#pageTitle { font-size: 22pt; font-weight: 700; color: #16324f; }
            QPushButton { background: #ffffff; border: 1px solid #c8d1df;
                          border-radius: 6px; padding: 7px 12px; }
            QPushButton:hover { background: #e8f1ff; }
            QPushButton#primaryButton { background: #1769aa; color: white;
                                        font-weight: 600; }
            QLineEdit, QPlainTextEdit, QTableWidget, QComboBox, QSpinBox,
            QDoubleSpinBox, QTabWidget::pane {
                background: white; border: 1px solid #c8d1df; border-radius: 4px;
            }
            QHeaderView::section { background: #e8edf5; padding: 5px; }
        """
    return """
        QWidget { background: #101722; color: #e5edf7; font-size: 10pt; }
        QMainWindow, QStackedWidget { background: #101722; }
        QFrame#sidebar { background: #172231; }
        QLabel#pageTitle { font-size: 22pt; font-weight: 700; color: #8ec5ff; }
        QPushButton { background: #202e40; border: 1px solid #34465c;
                      border-radius: 6px; padding: 7px 12px; }
        QPushButton:hover { background: #2c4058; }
        QPushButton#primaryButton { background: #1769aa; color: white;
                                    font-weight: 600; }
        QLineEdit, QPlainTextEdit, QTableWidget, QComboBox, QSpinBox,
        QDoubleSpinBox, QTabWidget::pane {
            background: #172231; border: 1px solid #34465c; border-radius: 4px;
        }
        QHeaderView::section { background: #202e40; padding: 5px; }
        QListWidget { background: #172231; border: none; }
        QListWidget::item { padding: 10px; border-radius: 5px; }
        QListWidget::item:selected { background: #1769aa; color: white; }
    """


__all__ = ["DesktopSettings", "SettingsPage", "theme_stylesheet"]
