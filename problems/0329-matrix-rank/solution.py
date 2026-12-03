import numpy as np

def matrix_rank(A: np.ndarray, tol: float = 1e-10) -> int:
    """
    Compute the rank of a matrix.
    
    Args:
        A: Input matrix of shape (m, n)
        tol: Tolerance for considering values as zero
    
    Returns:
        The rank of the matrix (integer)
    """
    # Your code here
    A=np.array(A)
    s = np.linalg.svd(A, compute_uv=False)
    manual_rank = int(np.sum(s > tol))
    return manual_rank
    pass