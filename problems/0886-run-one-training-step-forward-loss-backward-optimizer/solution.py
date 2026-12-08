import torch
import torch.nn as nn
import torch.nn.functional as F

def train_one_step(model: nn.Module, x: torch.Tensor, y: torch.Tensor, lr: float) -> float:
    # TODO: build an SGD optimizer, run one full forward/loss/backward/step cycle,
    # and return the pre-update loss as a Python float.
    criterion = nn.MSELoss()
    opt=torch.optim.SGD(model.parameters(),lr)
    opt.zero_grad()
    yb=model(x)
    loss=criterion(yb,y)
    loss.backward()
    opt.step()
    return loss.item()
    pass
