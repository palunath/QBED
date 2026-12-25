"""Compatibility-gated matrix comparison and Pareto visualization."""

from __future__ import annotations

import hashlib

import numpy as np
import streamlit as st
from qiskit.exceptions import QiskitError
from qiskit.transpiler.exceptions import TranspilerError

from qbed.benchmarker import (
    BenchmarkConfig,
    ComparisonConfig,
    ComparisonRun,
    generate_matrix_families,
    pareto_front,
    run_method_comparison,
)
from qbed.discovery import analyze_matrix, select_strategies
from qbed.experiments import ComparisonStore
from qbed.web.matrix_input import load_matrix_upload, parse_matrix_text
from qbed.visualization import matrix_text


_PARETO_OBJECTIVES = {
    "Normalization alpha": "alpha",
    "Alpha / spectral norm": "alpha_over_spectral_norm",
    "Alpha-weighted two-qubit count": "alpha_weighted_two_qubit_count",
    "Total qubits": "total_qubits",
    "Transpiled circuit size": "transpiled_size",
    "Transpiled depth": "transpiled_depth",
    "Transpiled two-qubit gate count": "transpiled_two_qubit_gate_count",
    "Verified block error": "transpiled_verification_error",
    "Construction time": "construction_seconds",
    "Transpilation time": "transpilation_seconds",
}


def _matrix_input() -> tuple[np.ndarray | None, dict[str, object]]:
    source = st.radio(
        "Matrix source",
        ("Built-in matrix family", "Manual entry", "CSV / NPY upload"),
        horizontal=True,
    )
    try:
        if source == "Built-in matrix family":
            dimension = st.selectbox("Dimension", (2, 3, 4, 8, 16), index=2)
            seed = st.number_input("Family seed", min_value=0, value=2026, step=1)
            cases = generate_matrix_families(seed=int(seed), dimension=int(dimension))
            case_by_id = {case.case_id: case for case in cases}
            selected = st.selectbox(
                "Deterministic test case",
                tuple(case_by_id),
                format_func=lambda case_id: (
                    f"{case_by_id[case_id].family}: {case_id}"
                ),
            )
            case = case_by_id[selected]
            return case.matrix, {
                "case_id": case.case_id,
                "family": case.family,
                "seed": case.seed,
                "description": case.description,
            }
        if source == "Manual entry":
            text = st.text_area(
                "Matrix values",
                value="1, 0\n0, 0.5",
                help="Comma-separated values; use one line per row. Complex values accept j or i.",
            )
            return parse_matrix_text(text), {"source": "manual"}
        upload = st.file_uploader("Upload a local CSV or NPY matrix", type=["csv", "npy"])
        if upload is None:
            st.info("Choose a local file; uploaded matrix data remains in this process.")
            return None, {"source": "upload"}
        matrix = load_matrix_upload(upload.name, upload.getvalue())
        return matrix, {"source": "upload", "filename": upload.name}
    except (TypeError, ValueError) as error:
        st.error(f"Matrix input error: {error}")
        return None, {"source": source}


def _comparison_rows(
    run: ComparisonRun, objectives: tuple[str, ...]
) -> list[dict[str, object]]:
    front_ids = {
        item.method_id
        for item in pareto_front(run.benchmarks, objectives=objectives)
    }
    return [
        {
            "Method": item.name,
            "Pareto": item.method_id in front_ids,
            "Alpha": item.alpha,
            "Alpha / ||A||2": item.alpha_over_spectral_norm,
            "Qubits": item.source_circuit.num_qubits,
            "Source gates": item.source_size,
            "Transpiled gates": item.transpiled_size,
            "Transpiled depth": item.transpiled_depth,
            "2-qubit gates": item.transpiled_two_qubit_gate_count,
            "2-qubit depth": item.transpiled_two_qubit_depth,
            "Build s": item.construction_seconds,
            "Transpile s": item.transpilation_seconds,
            "Error": item.transpiled_verification.block_error,
            "Verification": item.transpiled_verification.status,
            "Implementation": item.implementation_version,
        }
        for item in run.benchmarks
    ]


def _matrix_signature(matrix: np.ndarray) -> str:
    contiguous = np.ascontiguousarray(matrix)
    return hashlib.sha256(contiguous.view(np.uint8)).hexdigest()


def render_method_comparison(store: ComparisonStore) -> None:
    st.title("Method comparison")
    st.caption(
        "Small, reproducible matrix cases · independently verified circuits · "
        "no external service receives matrix data."
    )
    st.warning(
        "Only QBED-integrated methods are executed. Literature methods without "
        "a tested adapter are shown as reference-only, never as measured results."
    )
    matrix, provenance = _matrix_input()
    if matrix is None:
        _show_saved_comparisons(store)
        return

    properties = analyze_matrix(matrix)
    st.subheader("Input matrix and analysis")
    st.caption(
        f"Shape {properties.shape} · finite: {properties.finite} · "
        f"rank: {properties.rank} · density: {properties.density}"
    )
    st.dataframe(
        matrix_text(matrix[:16, :16]),
        hide_index=True,
        width="stretch",
    )
    if matrix.shape[0] > 16 or matrix.shape[1] > 16:
        st.caption("Input preview is limited to the first 16 rows and columns.")
    if properties.warnings:
        st.info("Analysis notes: " + " ".join(properties.warnings))

    max_qubits = st.number_input(
        "Dense verification qubit limit",
        min_value=1,
        max_value=9,
        value=9,
        help="Hard-capped at 9 qubits to bound statevector and unitary memory.",
    )
    assessments = select_strategies(
        matrix,
        max_dense_qubits=int(max_qubits),
    )
    st.subheader("Registered method compatibility")
    st.dataframe(
        [
            {
                "Method": item.name,
                "Registry status": item.status.value,
                "Matrix compatible": item.matrix_compatible,
                "Within resource limit": item.within_resource_limit,
                "Executable here": item.runnable,
                "Published": item.published,
                "External code": item.external_implementation,
                "QBED integrated": item.qbed_integrated,
                "Independently verified": item.independently_verified,
                "Reason": item.reason,
            }
            for item in assessments
        ],
        hide_index=True,
        width="stretch",
    )
    runnable_methods = tuple(item.method_id for item in assessments if item.runnable)
    selected_methods = st.multiselect(
        "Methods to execute",
        runnable_methods,
        default=runnable_methods,
        format_func=lambda method_id: next(
            item.name for item in assessments if item.method_id == method_id
        ),
    )
    compression_threshold = st.number_input(
        "FABLE transformed-angle compression threshold",
        min_value=0.0,
        value=0.0,
        format="%.8g",
        help="Applied to FABLE Walsh-domain rotation angles, not input matrix entries.",
    )
    seed = st.number_input("Transpiler seed", min_value=0, value=0, step=1)
    optimization = st.selectbox(
        "Transpiler optimization level", (0, 1, 2, 3), index=0
    )
    verification_tolerance = st.number_input(
        "Verification tolerance",
        min_value=0.0,
        value=1e-10,
        format="%.3e",
        help="Numerical threshold for the source circuit; passing is not a proof of equality.",
    )
    transpiled_verification_tolerance = st.number_input(
        "Transpiled verification tolerance",
        min_value=0.0,
        value=float(verification_tolerance),
        format="%.3e",
        help=(
            "Numerical threshold for the transpiled circuit. A larger value can "
            "accept optimization-induced error; the measured error remains visible."
        ),
    )
    basis = st.selectbox(
        "Common transpilation basis",
        (
            ("rz", "sx", "x", "cx"),
            ("u", "cx"),
            ("ry", "rz", "cx", "x"),
        ),
        format_func=lambda gates: ", ".join(gates),
    )
    objective_labels = st.multiselect(
        "Pareto minimization objectives",
        tuple(_PARETO_OBJECTIVES),
        default=(
            "Transpiled circuit size",
            "Transpiled depth",
            "Transpiled two-qubit gate count",
            "Verified block error",
        ),
    )
    objective_names = tuple(_PARETO_OBJECTIVES[label] for label in objective_labels)
    if not objective_names:
        st.warning("Select at least one minimization objective for the Pareto analysis.")

    if st.button(
        "Run selected comparisons",
        type="primary",
        disabled=not selected_methods or not objective_names,
    ):
        config = ComparisonConfig(
            benchmark=BenchmarkConfig(
                seed_transpiler=int(seed),
                optimization_level=int(optimization),
                basis_gates=tuple(basis),
            ),
            verification_tolerance=float(verification_tolerance),
            transpiled_verification_tolerance=float(
                transpiled_verification_tolerance
            ),
            max_dense_qubits=int(max_qubits),
            fable_compression_threshold=float(compression_threshold),
        )
        try:
            with st.spinner("Building, transpiling, and independently verifying circuits..."):
                run = run_method_comparison(
                    matrix,
                    method_ids=selected_methods,
                    config=config,
                )
        except (
            TypeError,
            ValueError,
            OverflowError,
            FloatingPointError,
            ImportError,
            OSError,
            QiskitError,
            TranspilerError,
        ) as error:
            st.error(f"Comparison failed: {error}")
            return
        st.session_state["qbed_latest_comparison"] = (
            run,
            provenance,
            _matrix_signature(matrix),
        )

    latest = st.session_state.get("qbed_latest_comparison")
    if latest is not None:
        run, run_provenance, run_signature = latest
        if run_signature != _matrix_signature(matrix):
            st.info("The previous result belongs to a different matrix input.")
            _show_saved_comparisons(store)
            return
        if not objective_names:
            st.info("Select a Pareto objective to display this run's comparison table.")
            _show_saved_comparisons(store)
            return
        st.subheader("Measured comparison results")
        if not run.benchmarks:
            st.info("No selected method was executable for this matrix and resource cap.")
        else:
            st.dataframe(
                _comparison_rows(run, objective_names),
                hide_index=True,
                width="stretch",
            )
            st.caption(
                "Rows report circuits constructed and measured in this run. "
                "Timing columns are environment-dependent; Pareto membership is "
                "recomputed for the selected objectives."
            )
            st.json(
                {
                    "matrix shape": run.matrix.shape,
                    "transpiler basis": run.config.benchmark.basis_gates,
                    "transpiler seed": run.config.benchmark.seed_transpiler,
                    "optimization level": run.config.benchmark.optimization_level,
                    "verification tolerance": run.config.verification_tolerance,
                    "transpiled verification tolerance": (
                        run.config.transpiled_verification_tolerance
                        if run.config.transpiled_verification_tolerance is not None
                        else run.config.verification_tolerance
                    ),
                    "versions": dict(run.library_versions),
                }
            )
            comparison_name = st.text_input(
                "Saved comparison name", value="Method comparison"
            )
            if st.button("Save comparison locally"):
                try:
                    record = store.save(
                        run,
                        name=comparison_name,
                        provenance=run_provenance,
                        pareto_objectives=objective_names,
                    )
                except (TypeError, ValueError, OSError) as error:
                    st.error(f"Unable to save comparison: {error}")
                else:
                    st.success(f"Saved comparison {record.comparison_id} locally.")
    _show_saved_comparisons(store)


def _show_saved_comparisons(store: ComparisonStore) -> None:
    records = store.list_comparisons()
    st.subheader("Saved comparisons")
    if not records:
        st.info("No method comparisons have been saved.")
        return
    st.dataframe(
        [
            {
                "ID": item.comparison_id[:12],
                "Name": item.name,
                "Created": item.created_at,
                "Dimension": item.matrix_shape,
                "Candidates": len(item.benchmarks),
                "Pareto front": ", ".join(
                    item.pareto_candidate_ids or item.pareto_method_ids
                ),
            }
            for item in records[:20]
        ],
        hide_index=True,
        width="stretch",
    )
    selected_id = st.selectbox(
        "Comparison archive",
        tuple(item.comparison_id for item in records[:20]),
        format_func=lambda comparison_id: next(
            f"{item.name} ({item.comparison_id[:12]})"
            for item in records
            if item.comparison_id == comparison_id
        ),
    )
    st.download_button(
        "Download comparison archive",
        data=store.export_bytes(selected_id),
        file_name=f"qbed-comparison-{selected_id}.zip",
        mime="application/zip",
    )


__all__ = ["render_method_comparison"]
