import torch

def batch_normalization(
    X: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    epsilon: float = 1e-5
) -> torch.Tensor:

    mu = X.mean(dim=(0, 2, 3), keepdim=True)

    var = X.var(dim=(0, 2, 3), unbiased=False, keepdim=True)

    x_norm = (X - mu) / torch.sqrt(var + epsilon)

    gamma = gamma.reshape(1, -1, 1, 1)
    beta = beta.reshape(1, -1, 1, 1)

    y = gamma * x_norm + beta

    return y