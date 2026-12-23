from io import BytesIO

import numpy as np
import pytest

from qbed.web.matrix_input import load_matrix_upload, parse_matrix_text


def test_matrix_text_parser_handles_complex_values_and_semicolon_rows():
    matrix = parse_matrix_text("1, 0.5i; -2j, (3+4j)")

    assert np.array_equal(
        matrix,
        np.array([[1.0, 0.5j], [-2j, 3.0 + 4j]], dtype=complex),
    )


def test_csv_and_npy_uploads_are_bounded_and_do_not_use_pickle():
    csv = load_matrix_upload("matrix.CSV", b"1,2\n3,4\n")
    npy_buffer = BytesIO()
    np.save(npy_buffer, np.eye(2))
    npy = load_matrix_upload("matrix.npy", npy_buffer.getvalue())

    assert np.array_equal(csv, [[1, 2], [3, 4]])
    assert np.array_equal(npy, np.eye(2))


@pytest.mark.parametrize(
    "filename,payload",
    [
        ("bad.txt", b"1,2"),
        ("bad.csv", b"1,2\n3"),
        ("bad.csv", b"\xff"),
        ("empty.csv", b""),
    ],
)
def test_invalid_matrix_uploads_report_clear_errors(filename, payload):
    with pytest.raises(ValueError):
        load_matrix_upload(filename, payload)


def test_oversized_upload_and_pickle_array_are_rejected():
    with pytest.raises(ValueError, match="limited"):
        load_matrix_upload("huge.csv", b"0" * (8 * 1024 * 1024 + 1))

    npy_buffer = BytesIO()
    np.save(npy_buffer, np.array([{"unsafe": True}], dtype=object))
    with pytest.raises(ValueError, match="Unable to load"):
        load_matrix_upload("object.npy", npy_buffer.getvalue())


def test_npy_declared_shape_is_checked_before_array_allocation():
    npy_buffer = BytesIO()
    np.lib.format.write_array_header_1_0(
        npy_buffer,
        {
            "descr": np.dtype("float64").str,
            "fortran_order": False,
            "shape": (1_000_000_000, 1_000_000_000),
        },
    )

    with pytest.raises(ValueError, match="dimensions"):
        load_matrix_upload("oversized.npy", npy_buffer.getvalue())
