import torch

def instance_normalization(X: torch.Tensor,
                           gamma: torch.Tensor,
                           beta: torch.Tensor,
                           epsilon: float = 1e-5) -> torch.Tensor:
    mu = X.mean(dim=(2, 3), keepdim=True)
    var = X.var(dim=(2, 3), unbiased=False, keepdim=True)
    X_norm = (X - mu) / torch.sqrt(var + epsilon)
    gamma = gamma.reshape(1, -1, 1, 1)
    beta = beta.reshape(1, -1, 1, 1)
    return gamma * X_norm + beta