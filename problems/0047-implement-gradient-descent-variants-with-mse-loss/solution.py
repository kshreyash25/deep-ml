import torch

def gradient_descent(X: torch.Tensor, y: torch.Tensor, weights: torch.Tensor, 
                    learning_rate: float, n_epochs: int, 
                    batch_size: int = 1, method: str = 'batch') -> torch.Tensor:
    """
    Implements three variants of gradient descent: Batch, Stochastic, and Mini-Batch.
    Uses Mean Squared Error (MSE) as the loss function.
    
    Args:
        X: Feature matrix of shape (m, n)
        y: Target values of shape (m,)
        weights: Initial weights of shape (n,)
        learning_rate: Step size for gradient descent
        n_epochs: Number of complete passes through the dataset
        batch_size: Size of batches for mini-batch gradient descent (default: 1)
        method: Type of gradient descent ('batch', 'stochastic', or 'mini_batch')
    
    Returns:
        Optimized weights as a tensor
    """
    # Your implementation here
    m = X.shape[0]
    if method == "batch":
        batch_size = m
    elif method == "stochastic":
        batch_size = 1
    elif method == "mini_batch":
        batch_size=batch_size
    for epoch in range(n_epochs):
        for i in range(0, m, batch_size):
            Xb = X[i:i+batch_size]
            yt = y[i:i+batch_size]
            yb = Xb @ weights
            k = Xb.shape[0]
            g = 2 * (Xb.T @ (yb - yt)) / k
            weights -= learning_rate * g

    return weights
    pass
