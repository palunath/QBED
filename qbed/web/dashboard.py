"""Dashboard page and the explicitly-triggered local pytest runner."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import streamlit as st

from qbed.discovery import analyze_matrix, assess_methods
from qbed.experiments import ExperimentStore


def _read_test_status(path: Path) -> dict[str, object] | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as stream:
        return json.load(stream)


def _run_tests(root: Path, status_path: Path) -> dict[str, object]:
    try:
        result = subprocess.run(
            [sys.executable, "-m", "pytest", "-q"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
    except subprocess.TimeoutExpired as error:
        payload: dict[str, object] = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "timeout",
            "return_code": None,
            "output": str(error),
        }
    except OSError as error:
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "failed_to_start",
            "return_code": None,
            "output": str(error),
        }
    else:
        payload = {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "status": "passed" if result.returncode == 0 else "failed",
            "return_code": result.returncode,
            "output": (result.stdout + result.stderr)[-12_000:],
        }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    with status_path.open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return payload


def render_dashboard(store: ExperimentStore, project_root: Path) -> None:
    st.title("QBED laboratory")
    st.caption(
        "Quantum Block Encoding Discovery · local research prototype · "
        "no matrix data is sent to external services."
    )
    records = store.list_experiments()
    method_assessments = assess_methods(analyze_matrix(np.eye(1)))
    modules = [
        ("D2 builder", "Available"),
        ("Independent verifier", "Available"),
        ("Resource benchmarker", "Available"),
        ("Matrix analysis", "Available"),
        ("Method comparison and Pareto selection", "Available"),
        ("Experiment history", "Available"),
        ("Local web laboratory", "Available"),
        ("Autonomous method discovery", "Not implemented"),
    ]
    first, second, third = st.columns(3)
    first.metric("Recorded experiments", str(len(records)))
    second.metric(
        "Available construction methods",
        str(sum(item.status == "available" for item in method_assessments)),
    )
    third.metric(
        "Latest recorded experiment",
        records[0].created_at[:19] if records else "None",
    )

    st.subheader("Module status")
    st.dataframe(
        [
            {"Module": name, "Status": status} for name, status in modules
        ]
        + [
            {
                "Module": item.name,
                "Status": item.status.replace("_", " ").title(),
            }
            for item in method_assessments
        ],
        hide_index=True,
        width="stretch",
    )
    status_path = project_root / "results" / "test_status.json"
    status = _read_test_status(status_path)
    st.subheader("Automated tests")
    if status is None:
        st.info("No test run has been recorded by this laboratory yet.")
    else:
        st.write(
            f"Last run: {status.get('created_at')} · "
            f"status: {status.get('status')} · "
            f"exit code: {status.get('return_code')}"
        )
        with st.expander("Test output"):
            st.code(str(status.get("output", "")), language="text")
    if st.button("Run pytest now", type="secondary"):
        with st.spinner("Running the local pytest suite..."):
            _run_tests(project_root, status_path)
        st.rerun()

    st.subheader("Recent experiments")
    if not records:
        st.info("No experiments have been recorded.")
    else:
        st.dataframe(
            [
                {
                    "ID": item.experiment_id,
                    "Created": item.created_at,
                    "Method": item.method,
                    "Mode": item.mode,
                    "Dimension": item.matrix_shape,
                    "Validation": item.verification["status"],
                }
                for item in records[:10]
            ],
            hide_index=True,
            width="stretch",
        )
    st.subheader("Known limitations")
    st.write(
        "- D2 and the optional FABLE upstream adapter are integrated. FABLE "
        "requires requirements-fable.txt; S-FABLE, LS-FABLE, and other literature "
        "methods remain unimplemented or reference-only."
    )
    st.write(
        "- Float64 rotation synthesis may lose relative accuracy for tiny "
        "normalized coefficients; the builder reports such cases."
    )
    st.write(
        "- Dense numerical verification is limited to 9 qubits to bound memory use."
    )


__all__ = ["render_dashboard"]
