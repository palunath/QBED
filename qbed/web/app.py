"""Streamlit entry point for the private QBED research laboratory."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

from qbed.experiments import ComparisonStore, ExperimentStore
from qbed.web.benchmarks_page import render_benchmarks
from qbed.web.dashboard import render_dashboard
from qbed.web.history_page import render_history
from qbed.web.method_comparison_page import render_method_comparison
from qbed.web.new_experiment import render_new_experiment


ROOT = Path(__file__).resolve().parents[2]
STORE = ExperimentStore(ROOT / "results" / "experiments")
COMPARISON_STORE = ComparisonStore(ROOT / "results" / "comparisons")
st.set_page_config(
    page_title="QBED | Quantum Block Encoding Discovery",
    page_icon="Q",
    layout="wide",
)


def main() -> None:
    st.sidebar.title("QBED")
    page = st.sidebar.radio(
        "Laboratory",
        (
            "Dashboard",
            "New experiment",
            "History & compare",
            "Benchmarks",
            "Method comparison",
        ),
    )
    if page == "Dashboard":
        render_dashboard(STORE, ROOT)
    elif page == "New experiment":
        render_new_experiment(STORE)
    elif page == "History & compare":
        render_history(STORE)
    elif page == "Benchmarks":
        render_benchmarks(STORE)
    else:
        render_method_comparison(COMPARISON_STORE)


if __name__ == "__main__":
    main()
