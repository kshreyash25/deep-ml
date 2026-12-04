import numpy as np


def qr_decomposition(A: list[list[float]]) -> tuple[list[list[float]], list[list[float]]]:
    a = np.array(A, dtype=float)
    m, n = a.shape
    q = np.zeros((m, n), dtype=float)
    r = np.zeros((n, n), dtype=float)
    cols = a.T  # cols[k] is the k-th column of A, shape (m,)

    for j in range(n):
        v = cols[j].copy()
        for k in range(j):
            r[k, j] = np.dot(q[:, k], cols[j])
            v = v - r[k, j] * q[:, k]

        r[j, j] = np.linalg.norm(v)
        q[:, j] = v / r[j, j]

    return q.tolist(), r.tolist()