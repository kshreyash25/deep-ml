import torch

def adam_optimizer(f, grad, x0, learning_rate=0.001, beta1=0.9, beta2=0.999, epsilon=1e-8, num_iterations=10) -> torch.Tensor:
    """
    Implements Adam optimization algorithm using PyTorch's built-in optimizer.

    Args:
        f: The objective function to be optimized
        grad: A function that computes the gradient (unused; autograd is used instead)
        x0: Initial parameter values (torch.Tensor)
        learning_rate: The step size (default: 0.001)
        beta1: Exponential decay rate for the first moment estimates (default: 0.9)
        beta2: Exponential decay rate for the second moment estimates (default: 0.999)
        epsilon: A small constant for numerical stability (default: 1e-8)
        num_iterations: Number of iterations to run the optimizer (default: 10)

    Returns:
        torch.Tensor: Optimized parameters
    """
    # Your code here
    x0.requires_grad=True
    mt=torch.zeros_like(x0)
    vt=torch.zeros_like(x0)
    for t in range(1,num_iterations+1):
        fx=f(x0)
        fx.backward()
        grad=x0.grad
        mt=beta1*mt + (1-beta1)*grad
        vt=beta2*vt + (1-beta2)*(grad**2)
        mtb=mt/(1-(beta1**t))
        vtb=vt/(1-(beta2**t))
        with torch.no_grad():
            x0-=((learning_rate*mtb)/(epsilon+torch.sqrt(vtb)))
        x0.grad.zero_()
    return x0.detach()
    pass
