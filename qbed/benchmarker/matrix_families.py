"""Small deterministic matrix cases for bounded benchmark experiments."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

import numpy as np


@dataclass(frozen=True)
class MatrixCase:
    """A named input matrix with enough provenance to reproduce its generation."""

    case_id: str
    family: str
    matrix: np.ndarray
    seed: int
    description: str

    def __post_init__(self) -> None:
        values = np.array(self.matrix, dtype=np.complex128, copy=True)
        if values.ndim != 2 or values.shape[0] != values.shape[1]:
            raise ValueError("A benchmark matrix case must be square.")
        values.setflags(write=False)
        object.__setattr__(self, "matrix", values)


def _laplacian_1d(dimension: int) -> np.ndarray:
    matrix = 2.0 * np.eye(dimension)
    for index in range(dimension - 1):
        matrix[index, index + 1] = -1.0
        matrix[index + 1, index] = -1.0
    return matrix


def _iter_cases(dimension: int, seed: int) -> Iterator[MatrixCase]:
    rng = np.random.default_rng(seed)
    identity = np.eye(dimension, dtype=np.complex128)
    diagonal = rng.uniform(-1.0, 1.0, size=dimension)
    complex_diagonal = diagonal + 1j * rng.uniform(-1.0, 1.0, size=dimension)
    sparse_diagonal = np.zeros(dimension)
    sparse_diagonal[:: max(1, dimension // 4)] = 1.0
    first_row = np.zeros(dimension)
    first_row[: min(3, dimension)] = (1.0, -0.5, 0.25)[: min(3, dimension)]
    tridiagonal = 2.0 * identity
    for index in range(dimension - 1):
        tridiagonal[index, index + 1] = -1.0
        tridiagonal[index + 1, index] = -1.0
    banded = np.zeros((dimension, dimension), dtype=np.complex128)
    for offset in range(-2, 3):
        banded += np.diag(np.full(dimension - abs(offset), 1.0 / (abs(offset) + 1)), k=offset)
    adjacency = tridiagonal.copy()
    np.fill_diagonal(adjacency, 0.0)
    dense = rng.normal(size=(dimension, dimension))
    symmetric = dense + dense.T
    complex_dense = dense + 1j * rng.normal(size=(dimension, dimension))
    hermitian = complex_dense + complex_dense.conj().T
    left = rng.normal(size=dimension)
    right = rng.normal(size=dimension)
    low_rank = np.outer(left, right)
    toeplitz_column = rng.normal(size=dimension)
    toeplitz_row = np.concatenate(([toeplitz_column[0]], rng.normal(size=dimension - 1)))
    toeplitz = np.empty((dimension, dimension))
    for row in range(dimension):
        for column in range(dimension):
            toeplitz[row, column] = (
                toeplitz_column[row - column]
                if row >= column
                else toeplitz_row[column - row]
            )
    repeating_pattern = np.array([[1.0, -0.5], [0.25, 0.0]])
    repeating = np.tile(
        repeating_pattern,
        (int(np.ceil(dimension / 2)), int(np.ceil(dimension / 2))),
    )[:dimension, :dimension]
    periodic_laplacian = 2.0 * np.eye(dimension)
    for index in range(dimension):
        periodic_laplacian[index, (index + 1) % dimension] -= 1.0
        periodic_laplacian[index, (index - 1) % dimension] -= 1.0

    cases = (
        ("identity", "diagonal", identity, "Identity matrix."),
        ("diagonal-real", "diagonal", np.diag(diagonal), "Seeded real diagonal."),
        (
            "diagonal-complex",
            "diagonal",
            np.diag(complex_diagonal),
            "Seeded complex diagonal.",
        ),
        (
            "diagonal-sparse",
            "diagonal",
            np.diag(sparse_diagonal),
            "Diagonal with regularly spaced zero entries.",
        ),
        ("tridiagonal", "sparse", tridiagonal, "Symmetric tridiagonal stencil."),
        ("banded", "sparse", banded, "Five-diagonal banded matrix."),
        (
            "circulant",
            "sparse",
            np.array(
                [[first_row[(column - row) % dimension] for column in range(dimension)]
                 for row in range(dimension)],
                dtype=np.complex128,
            ),
            "Circulant matrix generated from a sparse first row.",
        ),
        ("adjacency-path", "sparse", adjacency, "Path-graph adjacency matrix."),
        ("laplacian-1d", "scientific", _laplacian_1d(dimension), "1D Dirichlet Laplacian stencil."),
        (
            "laplacian-periodic-1d",
            "scientific",
            periodic_laplacian,
            "1D periodic finite-difference Laplacian.",
        ),
        ("dense-random", "dense", dense, "Seeded dense real matrix."),
        ("dense-symmetric", "dense", symmetric, "Seeded real symmetric matrix."),
        ("dense-hermitian", "dense", hermitian, "Seeded complex Hermitian matrix."),
        ("dense-nonhermitian", "dense", complex_dense, "Seeded complex non-Hermitian matrix."),
        ("low-rank", "structured", low_rank, "Outer product with rank at most one."),
        ("toeplitz", "structured", toeplitz, "Seeded real Toeplitz matrix."),
        ("repeated-motif", "structured", repeating, "Repeated 2x2 coefficient motif."),
    )
    for case_id, family, matrix, description in cases:
        yield MatrixCase(case_id, family, matrix, seed, description)

    if dimension % 2 == 0:
        yield MatrixCase(
            "kronecker",
            "structured",
            np.kron(
                np.array([[1.0, 0.5], [-0.25, 0.75]]),
                np.eye(dimension // 2),
            ),
            seed,
            "Kronecker product with an identity factor.",
        )

    side = math_is_square(dimension)
    if side is not None:
        one_dimensional = _laplacian_1d(side)
        laplacian_2d = np.kron(np.eye(side), one_dimensional) + np.kron(
            one_dimensional, np.eye(side)
        )
        yield MatrixCase(
            "laplacian-2d",
            "scientific",
            laplacian_2d,
            seed,
            "Kronecker-sum 2D Dirichlet Laplacian on a square grid.",
        )


def math_is_square(dimension: int) -> int | None:
    """Return the integer side length for a perfect-square dimension."""
    side = int(np.sqrt(dimension))
    return side if side * side == dimension else None


def generate_matrix_families(
    *,
    seed: int = 2026,
    dimension: int = 4,
    max_working_bytes: int = 32 * 1024 * 1024,
) -> tuple[MatrixCase, ...]:
    """Create reproducible cases without dense dimensions above the caller's choice."""
    if not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if not isinstance(dimension, int) or dimension < 2:
        raise ValueError("dimension must be an integer of at least two.")
    if not isinstance(max_working_bytes, int) or max_working_bytes < 1:
        raise ValueError("max_working_bytes must be a positive integer.")
    estimated_working_bytes = dimension * dimension * np.dtype(np.complex128).itemsize * 24
    if estimated_working_bytes > max_working_bytes:
        raise ValueError(
            "Estimated dense-family working set exceeds max_working_bytes: "
            f"{estimated_working_bytes} > {max_working_bytes}."
        )
    return tuple(_iter_cases(dimension, seed))


__all__ = ["MatrixCase", "generate_matrix_families"]
