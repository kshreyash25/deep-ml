import numpy as np
def calculate_covariance_matrix(vectors: list[list[float]]) -> list[list[float]]:
    # Your code here
    a=np.array(vectors)
    mean=np.mean(a,axis=1,keepdims=True)
    m,n=np.shape(a)
    a=a-mean
    cov = np.zeros((m, m), dtype=float)
    for i in range(m):
        cov[i]=np.array([(np.sum(a[i]*a[j]))/(n-1) for j in range(m)])
    return cov