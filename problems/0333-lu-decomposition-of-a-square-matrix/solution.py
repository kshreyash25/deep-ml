import numpy as np


def lu_decomposition(A: list[list[float]]) -> tuple[np.ndarray, np.ndarray]:
    """
    Perform LU decomposition on a square matrix using Doolittle's method.

    Args:
        A: Square matrix as a list of lists

    Returns:
        tuple: (L, U) where L is lower triangular with 1s on the diagonal,
               U is upper triangular, and L @ U == A
    """
    a = np.array(A, dtype=np.float64)
    n = a.shape[0]
    L = np.eye(n, dtype=np.float64)
    U = np.zeros((n, n), dtype=np.float64)

    for i in range(n):
        for j in range(i, n):
            u_sum = sum(L[i, k] * U[k, j] for k in range(i))
            U[i, j] = a[i, j] - u_sum

        for r in range(i + 1, n):
            l_sum = sum(L[r, k] * U[k, i] for k in range(i))
            L[r, i] = (a[r, i] - l_sum) / U[i, i]

    return L, U