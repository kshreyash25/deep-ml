import torch

def adam_step(w, grad, m, v, t, lr, beta1, beta2, eps):
    """One Adam update with bias-corrected moments.

    Args:
        w: current parameters (torch.Tensor)
        grad: gradient of the loss w.r.t. w (torch.Tensor)
        m: first moment estimate (torch.Tensor)
        v: second moment estimate (torch.Tensor)
        t: timestep, 1-indexed (int)
        lr: learning rate (float)
        beta1: exp. decay for first moment (float)
        beta2: exp. decay for second moment (float)
        eps: numerical stability constant (float)

    Returns:
        Tuple (w_new, m_new, v_new) as torch.Tensor values.
    """
    # TODO: implement one bias-corrected Adam step
    m=beta1*m + (1-beta1)*grad
    v=beta2*v + (1-beta2)*(grad**2)
    mt=m/(1-beta1**t)
    vt=v/(1-beta2**t)
    w-=((lr*mt)/(eps+torch.sqrt(vt)))
    return w,m,v
    pass
