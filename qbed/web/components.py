"""Reusable Streamlit components for saved and in-progress experiments."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from qiskit import QuantumCircuit

from qbed.benchmarker import BenchmarkMetrics
from qbed.builders.d2_diagonal import ApproximationReport
from qbed.experiments import LoadedExperiment
from qbed.verifier import VerificationReport
from qbed.visualization import circuit_text, matrix_heatmap, matrix_text


def _matrix_plot(matrix: np.ndarray, key: str) -> None:
    part = st.selectbox(
        "Display component",
        ("Magnitude", "Real part", "Imaginary part"),
        key=f"{key}-part",
    )
    component = {
        "Magnitude": "magnitude",
        "Real part": "real",
        "Imaginary part": "imaginary",
    }[part]
    figure = matrix_heatmap(matrix, component=component)
    st.plotly_chart(figure, width="stretch", key=f"{key}-plot")
    if matrix.shape[0] > 16 or matrix.shape[1] > 16:
        st.caption("Table preview is limited to the first 16 rows and columns.")
    st.dataframe(
        matrix_text(matrix),
        hide_index=True,
        width="stretch",
    )


def _render_circuit(circuit: QuantumCircuit, label: str) -> None:
    st.caption(
        f"{label} · {circuit.num_qubits} qubits · {circuit.size()} operations · "
        f"depth {circuit.depth()}"
    )
    drawing = circuit_text(circuit)
    if drawing.endswith("... output truncated ..."):
        st.warning("Circuit text is truncated to protect browser responsiveness.")
    st.code(drawing, language="text")


def _render_status(status: str, prefix: str = "Verification") -> None:
    if status == "verified_within_tolerance":
        st.success(f"{prefix}: numerical verification passed within tolerance.")
    elif status == "failed":
        st.error(f"{prefix}: verification failed.")
    else:
        st.warning(f"{prefix}: verification was impossible at this size.")


def render_run(
    matrix: np.ndarray,
    circuit: QuantumCircuit,
    transpiled_circuit: QuantumCircuit,
    alpha: float,
    approximation: ApproximationReport,
    verification: VerificationReport,
    transpiled_verification: VerificationReport,
    metrics: BenchmarkMetrics,
    *,
    experiment_id: str | None = None,
) -> None:
    if experiment_id:
        st.caption(f"Experiment ID: `{experiment_id}`")
    first, second, third = st.columns(3)
    first.metric("Alpha", f"{alpha:.8g}")
    second.metric("System qubits", str(circuit.num_qubits - 1))
    third.metric("Ancillas", "1")
    _render_status(verification.status, "Before transpilation")
    _render_status(transpiled_verification.status, "After transpilation")

    tabs = st.tabs(["Circuits", "Matrices", "Resources", "Numerical report"])
    with tabs[0]:
        before, after = st.columns(2)
        with before:
            _render_circuit(circuit, "Before transpilation")
        with after:
            _render_circuit(transpiled_circuit, "After transpilation")
    with tabs[1]:
        for label, values in (
            ("Input A", matrix),
            ("Extracted block B", verification.block),
            ("Reconstructed alpha B", verification.reconstructed_matrix),
            ("Difference A - alpha B", verification.difference_matrix),
        ):
            st.subheader(label)
            if values is None:
                st.info("The verifier could not materialize this matrix.")
            else:
                _matrix_plot(
                    np.asarray(values),
                    f"{label}-{experiment_id or 'run'}",
                )
    with tabs[2]:
        st.dataframe(
            [
                {"Metric": key.replace("_", " "), "Value": str(value)}
                for key, value in metrics.to_dict().items()
            ],
            hide_index=True,
            width="stretch",
        )
        counts = dict(metrics.transpiled_gate_counts)
        gate_names = ("cx", "ry", "rz", "sx")
        figure = go.Figure(
            go.Bar(x=gate_names, y=[counts.get(name, 0) for name in gate_names])
        )
        figure.update_layout(
            title="Transpiled gate counts",
            xaxis_title="Gate",
            yaxis_title="Count",
            height=320,
        )
        st.plotly_chart(
            figure,
            width="stretch",
            key=f"gate-counts-{experiment_id or 'run'}",
        )
    with tabs[3]:
        st.write(
            {
                "mode": approximation.mode,
                "input tolerance": approximation.tolerance,
                "rotation tolerance (radians)": approximation.rotation_tolerance,
                "truncated entries": approximation.truncated_entries,
                "input Frobenius error bound": approximation.input_error_frobenius_bound,
                "rotation operator error bound": approximation.rotation_operator_error_bound,
                "combined theoretical block error bound": verification.theoretical_error_bound,
                "measured block error": verification.block_error,
                "relative block error": verification.relative_error,
                "unitarity error": verification.unitarity_error,
                "measured transpiled block error": transpiled_verification.block_error,
            }
        )
        warnings = tuple(
            dict.fromkeys(
                (
                    *approximation.numerical_warnings,
                    *verification.warnings,
                    *transpiled_verification.warnings,
                )
            )
        )
        if warnings:
            st.warning("Warnings and numerical limitations")
            for warning in warnings:
                st.write(f"- {warning}")
        else:
            st.info("No numerical or verification warnings were reported.")


def render_loaded_experiment(experiment: LoadedExperiment) -> None:
    metadata = experiment.metadata
    st.title(f"Experiment {metadata.experiment_id[:12]}")
    st.caption(
        f"{metadata.created_at} · {metadata.method} · {metadata.mode} · "
        f"shape {metadata.matrix_shape}"
    )
    _render_status(metadata.verification["status"], "Original circuit")
    _render_status(metadata.transpiled_verification["status"], "Transpiled circuit")
    tabs = st.tabs(["Circuits", "Matrices", "Resources", "Report"])
    with tabs[0]:
        left, right = st.columns(2)
        with left:
            _render_circuit(experiment.circuit, "Saved circuit")
        with right:
            _render_circuit(
                experiment.transpiled_circuit,
                "Saved transpiled circuit",
            )
    with tabs[1]:
        for name in (
            "input_matrix",
            "block",
            "reconstructed_matrix",
            "difference_matrix",
        ):
            if name in experiment.arrays:
                st.subheader(name.replace("_", " ").title())
                _matrix_plot(
                    experiment.arrays[name],
                    f"{metadata.experiment_id}-{name}",
                )
    with tabs[2]:
        st.json(metadata.benchmark)
        gate_counts = dict(metadata.benchmark["transpiled_gate_counts"])
        gate_names = ("cx", "ry", "rz", "sx")
        figure = go.Figure(
            go.Bar(
                x=gate_names,
                y=[gate_counts.get(name, 0) for name in gate_names],
            )
        )
        figure.update_layout(title="Transpiled gate counts", height=320)
        st.plotly_chart(
            figure,
            width="stretch",
            key=f"saved-gates-{metadata.experiment_id}",
        )
    with tabs[3]:
        st.json(
            {
                "parameters": metadata.parameters,
                "versions": metadata.library_versions,
                "approximation": metadata.approximation_report,
                "verification": metadata.verification,
                "transpiled verification": metadata.transpiled_verification,
                "warnings": metadata.warnings,
            }
        )


__all__ = ["render_loaded_experiment", "render_run"]
