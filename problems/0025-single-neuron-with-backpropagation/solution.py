import torch
import torch.nn as nn

def train_neuron(features: torch.Tensor, labels: torch.Tensor, initial_weights: torch.Tensor, initial_bias: float, learning_rate: float, epochs: int) -> tuple[list[float], float, list[float]]:
    """
    Simulates a single neuron with sigmoid activation and trains it using
    backpropagation with MSE loss via SGD.

    Args:
        features: Input feature tensor of shape (n_samples, n_features)
        labels: Binary label tensor of shape (n_samples,)
        initial_weights: Initial weight tensor of shape (n_features,)
        initial_bias: Initial bias scalar
        learning_rate: Learning rate for SGD
        epochs: Number of training epochs

    Returns:
        Tuple of (updated_weights, updated_bias, mse_values) all rounded to 4 decimal places
    """
    # Your code here
    features = torch.tensor(features, dtype=torch.float)
    labels = torch.tensor(labels, dtype=torch.float)
    initial_weights = torch.tensor(initial_weights, dtype=torch.float,requires_grad=True)
    initial_bias=torch.tensor(initial_bias,dtype=float,requires_grad=True)
    learning_rate=torch.tensor(learning_rate,dtype=float)
    mse_val=[]
    for _ in range(epochs):
        z=features@initial_weights + initial_bias
        z=torch.sigmoid(z)
        mse=F.mse_loss(z,labels)
        mse_val.append(round(mse.item(), 4))
        mse.backward()
        with torch.no_grad():
            initial_weights-=learning_rate*initial_weights.grad
            initial_bias-=learning_rate*initial_bias.grad
            initial_bias.grad.zero_()
            initial_weights.grad.zero_()
    torch.round(initial_weights,decimals=4)
    torch.round(initial_bias,decimals=4)
    return initial_weights.tolist(),initial_bias.tolist(),mse_val
    pass