"""Comparison table for actual recorded benchmark results."""

from __future__ import annotations

import streamlit as st

from qbed.experiments import ExperimentStore


def render_benchmarks(store: ExperimentStore) -> None:
    st.title("Benchmarks")
    records = store.list_experiments()
    if not records:
        st.info("Save an experiment to view measured benchmarks.")
        return
    st.caption(
        "Only actually recorded methods are shown. Transpilation settings and "
        "seeds are retained with every experiment."
    )
    st.dataframe(
        [
            {
                "ID": item.experiment_id[:12],
                "Method": item.method,
                "Dimension": item.matrix_shape,
                "Qubits": item.benchmark["qubits"],
                "CX": dict(item.benchmark["transpiled_gate_counts"]).get("cx", 0),
                "RY": dict(item.benchmark["transpiled_gate_counts"]).get("ry", 0),
                "RZ": dict(item.benchmark["transpiled_gate_counts"]).get("rz", 0),
                "SX": dict(item.benchmark["transpiled_gate_counts"]).get("sx", 0),
                "Depth": item.benchmark["transpiled_depth"],
                "2-qubit depth": item.benchmark["transpiled_two_qubit_depth"],
                "Build s": item.benchmark["construction_seconds"],
                "Transpile s": item.benchmark["transpilation_seconds"],
                "Error": item.benchmark["transpiled_verification_error"],
                "Validation": item.benchmark["transpiled_verification_status"],
            }
            for item in records
        ],
        hide_index=True,
        width="stretch",
    )


__all__ = ["render_benchmarks"]
