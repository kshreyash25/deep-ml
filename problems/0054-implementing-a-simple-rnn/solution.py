import torch

def rnn_forward(input_sequence, initial_hidden_state, Wx, Wh, b):

    X = torch.tensor(input_sequence, dtype=torch.float32)
    h = torch.tensor(initial_hidden_state, dtype=torch.float32)
    Wx = torch.tensor(Wx, dtype=torch.float32)
    Wh = torch.tensor(Wh, dtype=torch.float32)
    b = torch.tensor(b, dtype=torch.float32)

    for x in X:
        h = torch.tanh(Wx @ x + Wh @ h + b)

    return torch.round(h, decimals=4)