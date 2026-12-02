import numpy as np

def cosine_similarity(v1, v2):
    """
    Calculate the cosine_similarity of two vectors.
    Args:
        vec1 (numpy.ndarray): 1D array representing the first vector.
        vec2 (numpy.ndarray): 1D array representing the second vector.
    Returns:
        The cosine_similarity of the two vectors.
    """
    # Implement your code here
    dot=np.dot(v1,v2)
    mv1=(np.sum(v1**2))**0.5
    mv2=(np.sum(v2**2))**0.5
    return round(dot/(mv1*mv2),3)
    pass