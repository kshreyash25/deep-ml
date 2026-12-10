import torch

def group_normalization(X: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, G: int, eps: float = 1e-5) -> torch.Tensor:
    """
    Perform Group Normalization on a 4D input tensor.
    
    Args:
        X: torch tensor of shape (B, C, H, W), input data
        gamma: torch tensor of shape (1, C, 1, 1), scale parameter
        beta: torch tensor of shape (1, C, 1, 1), shift parameter
        num_groups: number of groups for normalization
        epsilon: small constant to avoid division by zero
    
    Returns:
        norm_X: torch tensor of shape (B, C, H, W), normalized output
    """
    B, C, H, W = X.shape
    assert C % G == 0
    X = X.reshape(B, G, C // G, H, W)
    mu = X.mean(dim=(2, 3, 4), keepdim=True)
    var = X.var(dim=(2, 3, 4),unbiased=False, keepdim=True)
    X_norm = (X - mu) / torch.sqrt(var + eps)
    X_norm = X_norm.reshape(B, C, H, W)

    gamma = gamma.reshape(1, C, 1, 1)
    beta = beta.reshape(1, C, 1, 1)

    return gamma * X_norm + beta