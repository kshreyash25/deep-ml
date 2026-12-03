import numpy as np
def orthogonal_projection(v, L):
    """
    Compute the orthogonal projection of vector v onto line L.

    :param v: The vector to be projected
    :param L: The line vector defining the direction of projection
    :return: List representing the projection of v onto L
    """
    v=np.array(v)
    l=np.array(L)
    op=(np.dot(v,l)/(np.sum(l**2)))*l
    return op
    pass
