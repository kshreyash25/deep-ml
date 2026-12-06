import torch

def compute_cross_entropy_loss(predicted_probs: torch.Tensor, true_labels: torch.Tensor, epsilon: float = 1e-15) -> float:
    """Compute average cross-entropy loss for multi-class classification.
    
    Args:
        predicted_probs: Tensor of predicted probabilities (batch_size, num_classes)
        true_labels: One-hot encoded true labels (batch_size, num_classes)
        epsilon: Small value for numerical stability
    
    Returns:
        Average cross-entropy loss as a float
    """
    m,n=true_labels.shape
    predicted_probs[predicted_probs<epsilon]=epsilon
    log_prob=torch.log(predicted_probs)
    prod=torch.mul(true_labels,log_prob)
    sm=torch.sum(prod)*(-1)
    return float(sm/m)
    pass