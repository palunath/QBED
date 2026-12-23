"""Local experiment history, reproducibility, comparison, and export."""

from __future__ import annotations

import streamlit as st
from qiskit.exceptions import QiskitError
from qiskit.transpiler.exceptions import TranspilerError

from qbed.experiments import ExperimentStore
from qbed.web.components import render_loaded_experiment


def render_history(store: ExperimentStore) -> None:
    st.title("History and comparison")
    records = store.list_experiments()
    if not records:
        st.info("No saved experiments yet.")
        return
    record_by_id = {record.experiment_id: record for record in records}
    ids = list(record_by_id)
    selected_id = st.selectbox(
        "Open saved experiment",
        ids,
        format_func=lambda value: (
            f"{record_by_id[value].created_at} · "
            f"{record_by_id[value].method} {record_by_id[value].matrix_shape} · "
            f"{value[:12]}"
        ),
    )
    selected = store.load(selected_id)
    render_loaded_experiment(selected)
    st.download_button(
        "Export experiment bundle",
        data=store.export_bytes(selected_id),
        file_name=f"qbed-{selected_id}.zip",
        mime="application/zip",
    )
    if st.button("Reproduce with saved parameters"):
        try:
            reproduced = store.reproduce(selected_id)
            parameters = selected.metadata.parameters
            reproduced_record = store.save(
                selected.arrays["input_matrix"],
                reproduced,
                mode=selected.metadata.mode,
                tolerance=float(parameters["tolerance"]),
                rotation_tolerance=float(parameters["rotation_tolerance"]),
            )
        except (
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
            OSError,
            QiskitError,
            TranspilerError,
        ) as error:
            st.error(f"Reproduction failed: {error}")
        else:
            st.success(
                f"Reproduced and saved as {reproduced_record.experiment_id}."
            )

    st.subheader("Compare experiments")
    compared_ids = st.multiselect(
        "Select experiments",
        ids,
        default=ids[: min(2, len(ids))],
        format_func=lambda value: (
            f"{record_by_id[value].created_at} · {value[:12]}"
        ),
    )
    if compared_ids:
        st.dataframe(
            [
                {
                    "ID": item.experiment_id,
                    "Method": item.method,
                    "Mode": item.mode,
                    "Shape": item.matrix_shape,
                    "Alpha": item.alpha,
                    "Validation": item.verification["status"],
                    "Block error": item.verification["block_error"],
                    "Qubits": item.benchmark["qubits"],
                    "Circuit size": item.benchmark["transpiled_size"],
                    "Depth": item.benchmark["transpiled_depth"],
                    "Build time (s)": item.benchmark["construction_seconds"],
                    "Transpile time (s)": item.benchmark["transpilation_seconds"],
                }
                for item in (record_by_id[value] for value in compared_ids)
            ],
            hide_index=True,
            width="stretch",
        )


__all__ = ["render_history"]
