"""Bounded matrix input helpers shared by the local web application."""

from __future__ import annotations

import ast
from io import BytesIO
import math
from pathlib import Path
import struct

import numpy as np


MAX_MATRIX_BYTES = 8 * 1024 * 1024
MAX_MATRIX_DIMENSION = 128
MAX_NPY_HEADER_BYTES = 10_000


def parse_matrix_text(text: str) -> np.ndarray:
    """Parse comma-separated real or complex values, one row per line."""
    normalized = text.strip().replace(";", "\n")
    if not normalized:
        raise ValueError("Enter at least one matrix row.")
    rows = []
    for row_number, line in enumerate(normalized.splitlines(), start=1):
        if not line.strip():
            continue
        if row_number > MAX_MATRIX_DIMENSION:
            raise ValueError(
                f"Matrix dimensions are limited to {MAX_MATRIX_DIMENSION} per side."
            )
        values = []
        for column_number, token in enumerate(line.split(","), start=1):
            if column_number > MAX_MATRIX_DIMENSION:
                raise ValueError(
                    f"Matrix dimensions are limited to {MAX_MATRIX_DIMENSION} per side."
                )
            token = token.strip().replace("i", "j").replace("I", "j")
            try:
                values.append(complex(token))
            except ValueError as error:
                raise ValueError(
                    f"Invalid number at row {row_number}, column {column_number}: "
                    f"{token!r}."
                ) from error
        rows.append(values)
    if not rows or any(len(row) != len(rows[0]) for row in rows):
        raise ValueError("Every matrix row must contain the same number of entries.")
    return _validate_matrix(np.asarray(rows, dtype=np.complex128))


def load_matrix_upload(filename: str, payload: bytes) -> np.ndarray:
    """Read a small CSV or non-pickled NPY upload."""
    if len(payload) > MAX_MATRIX_BYTES:
        raise ValueError(
            f"Matrix uploads are limited to {MAX_MATRIX_BYTES // (1024 * 1024)} MiB."
        )
    suffix = Path(filename).suffix.lower()
    if suffix == ".csv":
        try:
            text = payload.decode("utf-8-sig")
        except UnicodeDecodeError as error:
            raise ValueError("CSV uploads must use UTF-8 text encoding.") from error
        return parse_matrix_text(text)
    if suffix == ".npy":
        stream = BytesIO(payload)
        try:
            version = np.lib.format.read_magic(stream)
            if version == (1, 0):
                shape, _, dtype = np.lib.format.read_array_header_1_0(
                    stream, max_header_size=MAX_NPY_HEADER_BYTES
                )
            elif version == (2, 0):
                shape, _, dtype = np.lib.format.read_array_header_2_0(
                    stream, max_header_size=MAX_NPY_HEADER_BYTES
                )
            elif version == (3, 0):
                header_length_bytes = stream.read(4)
                if len(header_length_bytes) != 4:
                    raise ValueError("The NPY header is incomplete.")
                header_length = struct.unpack("<I", header_length_bytes)[0]
                if header_length > MAX_NPY_HEADER_BYTES:
                    raise ValueError("The NPY header exceeds the safe size limit.")
                header_bytes = stream.read(header_length)
                if len(header_bytes) != header_length:
                    raise ValueError("The NPY header is incomplete.")
                header = ast.literal_eval(header_bytes.decode("utf-8").strip())
                shape = header["shape"]
                dtype = np.dtype(header["descr"])
            else:
                raise ValueError(f"Unsupported NPY format version {version}.")
            if len(shape) != 2 or any(
                not isinstance(size, int)
                or size < 1
                or size > MAX_MATRIX_DIMENSION
                for size in shape
            ):
                raise ValueError(
                    f"NPY matrix dimensions must be between 1 and "
                    f"{MAX_MATRIX_DIMENSION}."
                )
            if dtype.kind not in "iufc":
                raise TypeError("NPY data must use a real or complex numeric dtype.")
            if math.prod(shape) * dtype.itemsize > MAX_MATRIX_BYTES:
                raise ValueError("The NPY array exceeds the safe uncompressed size limit.")
            matrix = np.load(
                BytesIO(payload),
                allow_pickle=False,
                max_header_size=MAX_NPY_HEADER_BYTES,
            )
        except (
            ValueError,
            TypeError,
            OSError,
            EOFError,
            UnicodeDecodeError,
            SyntaxError,
            KeyError,
        ) as error:
            raise ValueError(f"Unable to load this NPY matrix: {error}") from error
        return _validate_matrix(matrix)
    raise ValueError("Upload a .csv or .npy matrix file.")


def _validate_matrix(matrix: np.ndarray) -> np.ndarray:
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("The uploaded data must be a non-empty 2-D matrix.")
    if matrix.shape[0] > MAX_MATRIX_DIMENSION or matrix.shape[1] > MAX_MATRIX_DIMENSION:
        raise ValueError(
            f"Matrix dimensions are limited to {MAX_MATRIX_DIMENSION} per side "
            "in the local laboratory."
        )
    if matrix.dtype.kind not in "iufc":
        raise TypeError("The matrix must contain numeric values.")
    with np.errstate(over="ignore", invalid="ignore"):
        values = np.asarray(matrix, dtype=np.complex128)
    return values


__all__ = [
    "MAX_MATRIX_BYTES",
    "MAX_MATRIX_DIMENSION",
    "load_matrix_upload",
    "parse_matrix_text",
]
