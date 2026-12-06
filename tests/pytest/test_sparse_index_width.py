import numpy as np
from ngsolve import la


def test_sparse_coo_column_past_int32():
    high_column = 2**31 + 5
    matrix = la.SparseMatrixd.CreateFromCOO(
        np.array([0, 0], dtype=np.int64),
        np.array([high_column, 3], dtype=np.int64),
        [2.0, 7.0],
        1,
        high_column + 1,
    )

    values, indices, offsets = matrix.CSR()
    assert np.asarray(indices).dtype == np.dtype(np.int64)
    np.testing.assert_array_equal(np.asarray(indices), [3, high_column])
    np.testing.assert_array_equal(np.asarray(offsets), [0, 2])
    np.testing.assert_array_equal(np.asarray(values), [7.0, 2.0])
    assert matrix[0, high_column] == 2.0

    rows, columns, values = matrix.COO()
    np.testing.assert_array_equal(np.asarray(rows), [0, 0])
    np.testing.assert_array_equal(np.asarray(columns), [3, high_column])
    np.testing.assert_array_equal(np.asarray(values), [7.0, 2.0])
