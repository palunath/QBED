"""Reusable visualization primitives for matrices and circuit diagrams."""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
from numpy.typing import ArrayLike
from qiskit import QuantumCircuit


def matrix_heatmap(
    matrix: ArrayLike, *, component: str = "magnitude", title: str = ""
) -> go.Figure:
    """Create an interactive heatmap for a real or complex matrix."""
    values = np.asarray(matrix, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError("A matrix heatmap requires a two-dimensional array.")
    if component == "magnitude":
        plotted = np.hypot(values.real, values.imag)
        colorscale = "Viridis"
        zmid = None
    elif component == "real":
        plotted = values.real
        colorscale = "RdBu"
        zmid = 0.0
    elif component == "imaginary":
        plotted = values.imag
        colorscale = "RdBu"
        zmid = 0.0
    else:
        raise ValueError("component must be 'magnitude', 'real', or 'imaginary'.")
    figure = go.Figure(
        go.Heatmap(
            z=plotted,
            colorscale=colorscale,
            zmid=zmid,
            colorbar={"title": component.title()},
        )
    )
    figure.update_layout(
        title=title,
        height=380,
        margin={"l": 20, "r": 20, "t": 40 if title else 20, "b": 20},
        xaxis_title="Column",
        yaxis_title="Row",
    )
    return figure


def matrix_text(matrix: ArrayLike, *, limit: int = 16) -> list[list[str]]:
    """Format a bounded matrix preview without hiding imaginary components."""
    values = np.asarray(matrix, dtype=np.complex128)
    if values.ndim != 2:
        raise ValueError("A matrix preview requires a two-dimensional array.")
    if limit < 1:
        raise ValueError("limit must be positive.")
    return [
        [f"{value.real:.5g}{value.imag:+.5g}j" for value in row]
        for row in values[:limit, :limit]
    ]


def circuit_text(circuit: QuantumCircuit, *, max_characters: int = 24_000) -> str:
    """Return a readable Qiskit text diagram capped for browser display."""
    if max_characters < 1:
        raise ValueError("max_characters must be positive.")
    drawing = str(
        circuit.draw(
            output="text",
            fold=80,
            idle_wires=False,
        )
    )
    if len(drawing) > max_characters:
        return drawing[:max_characters] + "\n... output truncated ..."
    return drawing


__all__ = ["circuit_text", "matrix_heatmap", "matrix_text"]