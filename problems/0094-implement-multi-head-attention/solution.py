import torch
import torch.nn.functional as F
from typing import Tuple

def compute_qkv(X: torch.Tensor, W_q: torch.Tensor, W_k: torch.Tensor, W_v: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Compute Query, Key, and Value matrices.

    Args:
        X: Input matrix of shape (seq_len, d_model)
        W_q, W_k, W_v: Weight matrices of shape (d_model, d_model)

    Returns:
        Q, K, V matrices each of shape (seq_len, d_model)
    """
    # Your code here
    q=X@W_q
    k=X@W_k
    v=X@W_v
    return q,k,v

def self_attention(Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor) -> torch.Tensor:
    """
    Compute scaled dot-product self-attention.

    Args:
        Q: Query matrix of shape (seq_len, d_k)
        K: Key matrix of shape (seq_len, d_k)
        V: Value matrix of shape (seq_len, d_k)

    Returns:
        Attention output of shape (seq_len, d_k)
    """
    # Your code here
    dk=K.shape[-1]
    scores = (Q @ K.T) / (dk ** 0.5)
    weights = torch.softmax(scores, dim=-1)
    return weights@V

def multi_head_attention(Q, K, V, n_heads):
    seq_len, d_model = Q.shape
    d_head = d_model // n_heads

    Q = Q.reshape(seq_len, n_heads, d_head).transpose(0, 1)
    K = K.reshape(seq_len, n_heads, d_head).transpose(0, 1)
    V = V.reshape(seq_len, n_heads, d_head).transpose(0, 1)

    scores = (Q @ K.transpose(-2, -1)) / (d_head ** 0.5)
    weights = torch.softmax(scores, dim=-1)

    out = weights @ V

    return out.transpose(0, 1).reshape(seq_len, d_model)