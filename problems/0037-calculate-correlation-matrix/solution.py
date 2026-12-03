import numpy as np


def calculate_correlation_matrix(X, Y=None):
    X_arr = np.asarray(X, dtype=float)
    if X_arr.ndim != 2 or X_arr.shape[0] < 2 or X_arr.shape[1] == 0:
        raise ValueError("X must be a 2D array with at least 2 rows and 1 column")

    Xc = X_arr - np.mean(X_arr, axis=0, keepdims=True)
    norm_x = np.linalg.norm(Xc, axis=0, keepdims=True)

    if Y is None:
        num = Xc.T @ Xc
        denom = norm_x.T @ norm_x
    else:
        Y_arr = np.asarray(Y, dtype=float)
        if Y_arr.ndim != 2 or Y_arr.shape[1] == 0:
            raise ValueError("Y must be a 2D array with at least 1 column")
        if Y_arr.shape[0] != X_arr.shape[0]:
            raise ValueError("X and Y must have the same number of rows (samples)")

        Yc = Y_arr - np.mean(Y_arr, axis=0, keepdims=True)
        norm_y = np.linalg.norm(Yc, axis=0, keepdims=True)
        num = Xc.T @ Yc
        denom = norm_x.T @ norm_y

    corr = np.zeros_like(num, dtype=float)
    valid = denom > 0.0
    corr[valid] = num[valid] / denom[valid]
    return np.clip(corr, -1.0, 1.0)