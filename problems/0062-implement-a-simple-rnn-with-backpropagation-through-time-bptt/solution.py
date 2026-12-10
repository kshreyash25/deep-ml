import torch
import torch.nn as nn

class SimpleRNN(nn.Module):
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        """
        Initializes the RNN with random weights and zero biases using PyTorch modules.
        """
        super(SimpleRNN, self).__init__()
        self.hidden_size = hidden_size
        self.rnn_cell = nn.RNNCell(input_size, hidden_size, nonlinearity='tanh')
        self.fc = nn.Linear(hidden_size, output_size)

        # Initialize weights with small random values (std=0.01) and zero biases
        nn.init.normal_(self.rnn_cell.weight_ih, mean=0.0, std=0.01)
        nn.init.normal_(self.rnn_cell.weight_hh, mean=0.0, std=0.01)
        nn.init.zeros_(self.rnn_cell.bias_ih)
        nn.init.zeros_(self.rnn_cell.bias_hh)
        nn.init.normal_(self.fc.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.fc.bias)

        self.optimizer = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x.new_zeros(self.hidden_size)
        outputs = []
        for xt in x:
            h = self.rnn_cell(xt, h)
            out = self.fc(h)
            outputs.append(out)
        return torch.stack(outputs)
    def backward(self, x, y, learning_rate):
        self.optimizer = torch.optim.SGD(self.parameters(),lr=learning_rate)
        self.optimizer.zero_grad()
        y_pred = self.forward(x)
        loss = 0.5 * torch.sum((y_pred - y) ** 2)
        loss.backward()
        self.optimizer.step()
