import numpy
def calculate_matrix_mean(matrix: list[list[float]], mode: str) -> list[float]:
    if(mode=='row'):
        a=numpy.array(matrix)
        return numpy.mean(a,axis=1)
    else:
        a=numpy.array(matrix)
        return numpy.mean(a,axis=0)