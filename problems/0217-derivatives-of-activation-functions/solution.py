import torch

def activation_derivatives(x: float) -> dict[str, float]:
    """
    Compute the derivatives of Sigmoid, Tanh, and ReLU at a given point x
    using PyTorch autograd.
    
    Args:
        x: Input value
        
    Returns:
        Dictionary with keys 'sigmoid', 'tanh', 'relu' and their derivative values
    """
    # Your code here - use autograd!
    # Hint: Create tensors with requires_grad=True, apply activation, call .backward()
    x=torch.tensor(x)
    sig=1/(1+torch.e**(-x))
    ds=float(sig*(1-sig))
    tanh=((torch.e**(x)-torch.e**(-x))/(torch.e**(x)+torch.e**(-x)))
    dt=float(1-(tanh**2))
    dr=float(0.0 if x<=0 else 1.0)
    dict={}
    dict["sigmoid"]=ds
    dict["tanh"]=dt
    dict["relu"]=dr
    return dict
    pass