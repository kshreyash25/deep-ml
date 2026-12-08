import torch
from torch.utils.data import TensorDataset, DataLoader
import math
def batch_stats(X, y):
    """Wrap X and y in TensorDataset + DataLoader(batch_size=4, shuffle=False).

    Return (num_batches, first_batch_X_shape_tuple).
    """
    # TODO
    m,n=X.size()
    t=tuple([4,n])
    return int(math.ceil(m/4)),t
    pass
