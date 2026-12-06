import torch
from typing import List

def log_softmax(scores: List[float]) -> torch.Tensor:
    """
    Compute the log-softmax of a 1D list of scores using PyTorch.
    Args:
        scores: list of floats
    Returns:
        torch.Tensor of log-softmax values
    """
    # Your code here
    scores=torch.tensor(scores)
    ex=torch.exp(scores)
    ex=ex/(torch.sum(ex))
    return torch.log(ex)
    pass
