import numpy as np
def determinant_4x4(matrix: list[list[int|float]]) -> float:
    # Your recursive implementation here
    a=np.array(matrix)
    det = np.linalg.det(a)
    return det
    pass