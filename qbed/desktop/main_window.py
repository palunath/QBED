"""Application shell and page navigation for the local QBED desktop."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QSettings, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QPushButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from qbed.core import registered_builders
from qbed.desktop.benchmark_lab import BenchmarkLabPage
from qbed.desktop.block_lab import BlockLabPage
from qbed.desktop.circuit_explorer import CircuitExplorerPage
from qbed.desktop.history_page import HistoryPage
from qbed.desktop.matrix_lab import MatrixLabPage
from qbed.desktop.quantum_addition_lab import QuantumAdditionLabPage
from qbed.desktop.settings_page import SettingsPage, theme_stylesheet
from qbed.desktop.storage import DesktopExperimentStore


class DashboardPage(QWidget):
    navigate = Signal(int)
    open_quantum_addition = Signal()

    def __init__(self, store: DesktopExperimentStore) -> None:
        super().__init__()
        self.store = store
        root = QVBoxLayout(self)
        title = QLabel("QBED Desktop")
        title.setObjectName("pageTitle")
        root.addWidget(title)
        root.addWidget(
            QLabel(
                "Local scientific workspace for matrices, block encodings, "
                "independent verification, and circuit inspection."
            )
        )
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        root.addWidget(self.summary)
        actions = QHBoxLayout()
        self.matrix_button = QPushButton("Open Matrix Lab")
        self.matrix_button.clicked.connect(lambda: self.navigate.emit(1))
        self.block_button = QPushButton("Build a block encoding")
        self.block_button.clicked.connect(lambda: self.navigate.emit(2))
        self.quantum_addition_button = QPushButton("Open Quantum Addition Lab")
        self.quantum_addition_button.clicked.connect(
            self.open_quantum_addition.emit
        )
        self.history_button = QPushButton("Open experiment history")
        self.history_button.clicked.connect(lambda: self.navigate.emit(5))
        actions.addWidget(self.matrix_button)
        actions.addWidget(self.block_button)
        actions.addWidget(self.quantum_addition_button)
        actions.addWidget(self.history_button)
        actions.addStretch(1)
        root.addLayout(actions)
        root.addWidget(QLabel("Recent local experiments"))
        self.recent = QLabel()
        self.recent.setWordWrap(True)
        root.addWidget(self.recent)
        root.addWidget(QLabel("Implementation status"))
        self.modules = QLabel()
        self.modules.setWordWrap(True)
        root.addWidget(self.modules)
        root.addStretch(1)
        self.refresh()

    def refresh(self) -> None:
        try:
            records = self.store.list_experiments()
        except (OSError, ValueError, TypeError) as error:
            summary = f"Experiment history cannot be read: {error}"
            records = ()
        else:
            summary = (
                f"{len(records)} saved experiments · "
                f"{len(registered_builders())} registered builders · "
                f"local storage: {self.store.root}"
            )
        self.summary.setText(summary)
        self.recent.setText(
            "\n".join(
                f"• {record.get('created_at')} · {record.get('name')} · "
                f"{record.get('method_id')} · {record.get('status')}"
                for record in records[:8]
            )
            or "No saved experiments yet."
        )
        self.modules.setText(
            "\n".join(
                (
                    "Matrix analysis and editor: available",
                    "D2 and SVD dilation: available",
                    "FABLE: optional upstream dependency",
                    "Unitary transformations E8.1/E8.2: available",
                    "Circulant/Fourier E8.3: available for exact power-of-two circulants",
                    "Quantum Addition Lab: independently verified LCU",
                    "Circuit verification and transpilation: local",
                )
            )
        )


class MainWindow(QMainWindow):
    PAGE_NAMES = (
        "Dashboard",
        "Matrix Lab",
        "Block Encoding Lab",
        "Circuit Explorer",
        "Benchmark Lab",
        "Experiment History",
        "Settings",
    )

    def __init__(self, *, storage_root: str | Path | None = None) -> None:
        super().__init__()
        self.setWindowTitle("QBED — Quantum Block Encoding Discovery")
        self.setMinimumSize(1100, 760)
        self.resize(1440, 920)
        self.settings = QSettings("QBED", "QBED Desktop")
        self.store = DesktopExperimentStore(storage_root)

        central = QWidget()
        central_layout = QHBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        self.setCentralWidget(central)
        sidebar = QFrame()
        sidebar.setObjectName("sidebar")
        sidebar.setMinimumWidth(210)
        sidebar.setMaximumWidth(250)
        sidebar_layout = QVBoxLayout(sidebar)
        brand = QLabel("QBED")
        brand.setStyleSheet("font-size: 20pt; font-weight: 700;")
        sidebar_layout.addWidget(brand)
        sidebar_layout.addWidget(QLabel("LOCAL SCIENTIFIC WORKSPACE"))
        self.navigation = QListWidget()
        for name in self.PAGE_NAMES:
            self.navigation.addItem(QListWidgetItem(name))
        self.navigation.setCurrentRow(0)
        sidebar_layout.addWidget(self.navigation, 1)
        version = QLabel("QBED desktop · local/offline")
        version.setWordWrap(True)
        sidebar_layout.addWidget(version)

        self.stack = QStackedWidget()
        central_layout.addWidget(sidebar)
        central_layout.addWidget(self.stack, 1)
        self.statusBar().showMessage(
            f"Local experiment store: {self.store.root}"
        )

        self.dashboard = DashboardPage(self.store)
        self.matrix_lab = MatrixLabPage()
        self.settings_page = SettingsPage(self.settings)
        self.quantum_addition_lab = QuantumAdditionLabPage(
            self.settings_page.current
        )
        self.matrix_workbench = QTabWidget()
        self.matrix_workbench.addTab(self.matrix_lab, "Matrix Lab")
        self.matrix_workbench.addTab(
            self.quantum_addition_lab, "Quantum Addition Lab"
        )
        self.block_lab = BlockLabPage(
            self.matrix_lab.current_matrix,
            self.settings_page.current,
            self.store,
        )
        self.circuit_explorer = CircuitExplorerPage()
        self.benchmark_lab = BenchmarkLabPage(
            self.matrix_lab.current_matrix,
            self.settings_page.current,
        )
        self.history_page = HistoryPage(self.store)
        for page in (
            self.dashboard,
            self.matrix_workbench,
            self.block_lab,
            self.circuit_explorer,
            self.benchmark_lab,
            self.history_page,
            self.settings_page,
        ):
            self.stack.addWidget(page)

        self.dashboard.navigate.connect(self.navigation.setCurrentRow)
        self.dashboard.open_quantum_addition.connect(self._open_quantum_addition)
        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.navigation.currentRowChanged.connect(self._page_changed)
        self.matrix_lab.matrix_changed.connect(self._matrix_changed)
        self.block_lab.result_ready.connect(self._build_finished)
        self.block_lab.experiments_changed.connect(self._experiments_changed)
        self.history_page.experiment_opened.connect(self._open_saved_experiment)
        self.settings_page.settings_changed.connect(self._settings_changed)
        self.quantum_addition_lab.result_ready.connect(
            self._quantum_addition_ready
        )
        self.setStyleSheet(
            theme_stylesheet(self.settings_page.current().theme)
        )
        self.block_lab.refresh_matrix()

    def _matrix_changed(self, _matrix, _description: str) -> None:
        self.block_lab.refresh_matrix()

    def _build_finished(self, result: object) -> None:
        self.circuit_explorer.set_result(result)
        self.navigation.setCurrentRow(3)

    def _open_quantum_addition(self) -> None:
        self.matrix_workbench.setCurrentWidget(self.quantum_addition_lab)
        self.navigation.setCurrentRow(1)

    def _quantum_addition_ready(self, _result: object) -> None:
        self._open_quantum_addition()

    def _experiments_changed(self) -> None:
        self.history_page.refresh()
        self.dashboard.refresh()

    def _open_saved_experiment(self, payload: object) -> None:
        metadata, arrays, circuit, transpiled_circuit = payload
        matrix = arrays.get("target_matrix", arrays["input_matrix"])
        self.matrix_lab.load_matrix(matrix)
        self.circuit_explorer.set_saved(circuit, transpiled_circuit, metadata)
        self.navigation.setCurrentRow(3)

    def _settings_changed(self, settings: object) -> None:
        self.setStyleSheet(theme_stylesheet(settings.theme))
        self.statusBar().showMessage("Desktop settings saved locally.")

    def _page_changed(self, index: int) -> None:
        if index == 0:
            self.dashboard.refresh()
        elif index == 2:
            self.block_lab.refresh_matrix()
        elif index == 4:
            self.benchmark_lab.status.setText(
                "Ready to compare methods using the current Matrix Lab target."
            )
        elif index == 5:
            self.history_page.refresh()

__all__ = ["MainWindow"]
