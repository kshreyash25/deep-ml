import torch
import torch.nn.functional as F

def softmax(scores: list[float]) -> list[float]:
    """
    Compute the softmax activation function using PyTorch's built-in API.
    Input:
      - scores: list of floats (logits)
    Returns:
      - list of floats representing the softmax probabilities.
    """
    # Your implementation here
    scores=torch.tensor(scores)
    ex=torch.exp(scores)
    ex=ex/(torch.sum(ex))
    return ex.tolist()
    pass
