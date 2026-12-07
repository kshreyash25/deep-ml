import numpy as np
import torch
import torch.nn.functional as F
from typing import Tuple

# DO NOT CHANGE SEED (used for deterministic init)
np.random.seed(42)

def _to_tensor(x: torch.Tensor | np.ndarray) -> torch.Tensor:
    return x if isinstance(x, torch.Tensor) else torch.as_tensor(x, dtype=torch.float32)

class Layer:
    def set_input_shape(self, shape: Tuple[int, ...]):
        self.input_shape = shape

    def layer_name(self) -> str:
        return self.__class__.__name__

    def parameters(self) -> int:
        return 0

    def forward_pass(self, X, training: bool = True):
        raise NotImplementedError

    def backward_pass(self, accum_grad):
        raise NotImplementedError

    def output_shape(self) -> Tuple[int, ...]:
        raise NotImplementedError

class Dense(Layer):
    def __init__(self, n_units: int, input_shape: Tuple[int, ...] | None = None):
        self.layer_input = None
        self.input_shape = input_shape
        self.n_units = n_units
        self.trainable = True
        self.W = None
        self.b = None
        self._opt = None

    def initialize(self, optimizer) -> None:

        limit = 1 / (self.input_shape[0] ** 0.5)

        self.W = torch.tensor(
            np.random.uniform(
                -limit, limit,
                (self.input_shape[0], self.n_units)
            ),
            dtype=torch.float32,
            requires_grad=True
        )

        self.b = torch.zeros(
            (1, self.n_units),
            dtype=torch.float32,
            requires_grad=True
        )

        self._opt = optimizer

    def number_of_parameters(self) -> int:
        return self.W.numel() + self.b.numel()

    def forward_pass(self, X, training: bool = True):

        X = torch.as_tensor(X, dtype=self.W.dtype)
        self.layer_input = X

        y = F.linear(X, self.W.T, self.b.squeeze(0))

        return y

    def backward_pass(self, accum_grad):
        accum_grad = torch.as_tensor(accum_grad, dtype=self.W.dtype)
        grad_input = (accum_grad) @ self.W.T

        if self.trainable:

            grad_W = self.layer_input.T @ accum_grad

            grad_b = torch.sum(
                accum_grad, dim=0, keepdim=True
            )

            with torch.no_grad():
                self.W.copy_(self._opt.update(self.W, grad_W))
                self.b.copy_(self._opt.update(self.b, grad_b))

        return grad_input