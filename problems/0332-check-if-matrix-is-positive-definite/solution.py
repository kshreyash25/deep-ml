import numpy as np

def check_positive_definite(matrix: list) -> dict:
    """
    Check if a matrix is positive definite and compute its eigenvalues.
    
    Args:
        matrix: A 2D list representing a square matrix
        
    Returns:
        dict with 'is_positive_definite' (bool) and 'eigenvalues' (list of floats sorted ascending)
    """
    # Your code here
    a=np.array(matrix,dtype=float)
    b=np.linalg.eigvals(a).astype(float)
    b=np.sort(b)
    b=np.real_if_close(b)
    rounded_eigs = [round(float(val), 4) for val in b]
    ans=all(val>0 for val in b)
    if not np.allclose(a, a.T):
        ans = False
    dict={}
    dict["is_positive_definite"]=ans
    dict["eigenvalues"]=rounded_eigs
    return dict