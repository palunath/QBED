"""Matrix input, analysis, D2 construction, and live result page."""

from __future__ import annotations

import numpy as np
import streamlit as st
from qiskit.exceptions import QiskitError
from qiskit.transpiler.exceptions import TranspilerError

from qbed.benchmarker import BenchmarkConfig, benchmark_d2
from qbed.builders import D2Builder
from qbed.discovery import MatrixProperties, analyze_matrix, assess_methods
from qbed.experiments import ExperimentStore
from qbed.web.components import render_run
from qbed.web.matrix_input import (
    MAX_MATRIX_DIMENSION,
    load_matrix_upload,
    parse_matrix_text,
)
from qbed.visualization import matrix_text


def _generated_matrix(name: str) -> np.ndarray:
    examples = {
        "Complex diagonal (3x3)": np.diag([1.0, 0.5 + 0.25j, -0.2j]),
        "Real signed diagonal (4x4)": np.diag([1.0, 0.5, -0.5, -1.0]),
        "Zero matrix (3x3)": np.zeros((3, 3)),
        "Non-diagonal (D2 incompatible)": np.array(
            [[1.0, 0.2], [0.0, 0.5]]
        ),
    }
    return examples[name]


def _matrix_entry() -> np.ndarray | None:
    source = st.radio(
        "Matrix source",
        ("Manual", "Generated", "CSV / NPY upload"),
        horizontal=True,
    )
    try:
        if source == "Manual":
            text = st.text_area(
                "Matrix values",
                value="1, 0\n0, 0.5j",
                help=(
                    "Comma-separated values; use one line per row. "
                    "Complex entries accept j or i."
                ),
            )
            return parse_matrix_text(text)
        if source == "Generated":
            name = st.selectbox(
                "Test matrix",
                (
                    "Complex diagonal (3x3)",
                    "Real signed diagonal (4x4)",
                    "Zero matrix (3x3)",
                    "Non-diagonal (D2 incompatible)",
                ),
            )
            return _generated_matrix(name)
        upload = st.file_uploader(
            "Upload a CSV or NPY matrix",
            type=["csv", "npy"],
        )
        if upload is None:
            st.info(
                "Choose a local CSV or NPY file. Uploaded data stays in this process."
            )
            return None
        return load_matrix_upload(upload.name, upload.getvalue())
    except (TypeError, ValueError) as error:
        st.error(f"Matrix input error: {error}")
        return None


def _show_properties(properties: MatrixProperties) -> None:
    st.subheader("Detected properties")
    st.json(
        {
            "shape": properties.shape,
            "rank": properties.rank,
            "spectral norm": properties.spectral_norm,
            "Frobenius norm": properties.frobenius_norm,
            "diagonal (within structural tolerances)": properties.is_diagonal,
            "exactly diagonal": properties.is_exactly_diagonal,
            "analysis tolerances": dict(properties.tolerances),
            "Hermitian": properties.is_hermitian,
            "unitary": properties.is_unitary,
            "sparsity": properties.sparsity,
            "minimum coefficient modulus": properties.minimum_magnitude,
            "maximum coefficient modulus": properties.maximum_magnitude,
            "condition number": properties.condition_number,
            "analysis warnings": properties.warnings,
        }
    )


def _d2_input_compatible(
    matrix: np.ndarray,
    properties: MatrixProperties,
    *,
    mode: str,
    tolerance: float,
) -> bool:
    if (
        matrix.ndim != 2
        or matrix.shape[0] != matrix.shape[1]
        or matrix.shape[0] > MAX_MATRIX_DIMENSION
        or not properties.finite
    ):
        return False
    if mode == "exact":
        return D2Builder().assess(matrix).applicable
    if mode != "approximate":
        return False
    off_diagonal = matrix.copy()
    np.fill_diagonal(off_diagonal, 0.0)
    return bool(
        np.all(np.hypot(off_diagonal.real, off_diagonal.imag) <= tolerance)
    )


def render_new_experiment(store: ExperimentStore) -> None:
    st.title("New experiment")
    matrix = _matrix_entry()
    if matrix is None:
        return
    properties = analyze_matrix(matrix)
    st.subheader("Input matrix")
    st.write(f"Shape: {properties.shape} · finite: {properties.finite}")
    st.dataframe(
        matrix_text(matrix),
        hide_index=True,
        width="stretch",
    )
    if matrix.shape[0] > 16 or matrix.shape[1] > 16:
        st.caption("Table preview is limited to the first 16 rows and columns.")
    _show_properties(properties)

    st.subheader("Method compatibility")
    assessments = assess_methods(properties)
    st.dataframe(
        [
            {
                "Method": item.name,
                "Status": item.status,
                "Reason": item.reason,
            }
            for item in assessments
        ],
        hide_index=True,
        width="stretch",
    )

    mode = st.selectbox("Construction mode", ("exact", "approximate"))
    tolerance = 0.0
    rotation_tolerance = 0.0
    if mode == "approximate":
        tolerance = st.number_input(
            "Input-entry truncation tolerance",
            min_value=0.0,
            value=0.0,
            format="%.8g",
            help="Absolute coefficient modulus. Entries at or below it may be discarded.",
        )
        rotation_tolerance = st.number_input(
            "Rotation omission tolerance (radians)",
            min_value=0.0,
            value=0.0,
            format="%.8g",
            help="Walsh-synthesis rotations at or below this angle may be omitted.",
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
        help="Numerical threshold only; passing it is not a mathematical proof.",
    )

    compatible = _d2_input_compatible(
        matrix,
        properties,
        mode=mode,
        tolerance=float(tolerance),
    )
    if not compatible:
        st.warning(
            "D2 cannot construct this matrix with the selected mode and tolerance."
        )
    if st.button(
        "Build, verify, benchmark, and save",
        type="primary",
        disabled=not compatible,
    ):
        config = BenchmarkConfig(
            seed_transpiler=int(seed),
            optimization_level=int(optimization),
        )
        try:
            with st.spinner("Constructing and independently verifying D2..."):
                run = benchmark_d2(
                    matrix,
                    mode=mode,
                    tolerance=float(tolerance),
                    rotation_tolerance=float(rotation_tolerance),
                    config=config,
                    verification_tolerance=float(verification_tolerance),
                )
            record = store.save(
                matrix,
                run,
                mode=mode,
                tolerance=float(tolerance),
                rotation_tolerance=float(rotation_tolerance),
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
            st.error(f"Experiment failed: {error}")
            return
        st.success(f"Experiment saved locally: {record.experiment_id}")
        render_run(
            matrix,
            run.circuit,
            run.transpiled_circuit,
            run.alpha,
            run.approximation_report,
            run.verification,
            run.transpiled_verification,
            run.metrics,
            experiment_id=record.experiment_id,
        )


__all__ = ["render_new_experiment"]
