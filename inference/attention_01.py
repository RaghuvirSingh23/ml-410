"""Assignment 01 · Single-head causal self-attention."""

import torch


def causal_attention(
    Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
) -> torch.Tensor:
    """Given Q, K and V of shape (4, 8), return an output of shape (4, 8).

    Implement the causal mask and numerically stable softmax yourself.
    Do not use built-in softmax or attention functions.
    """
    scores = Q @ K.T

    # applying the scaling factor
    scaling_factor = Q.shape[1]**0.5
    scores = scores/scaling_factor

    # applying the causal mask
    mask = torch.triu(torch.ones(Q.shape[0],Q.shape[0]), diagonal=1).bool()
    scores = scores.masked_fill(mask, -float('inf'))

    # applying the softmax function
    weights = scores - scores.amax(dim=1, keepdim=True)
    weights = torch.exp(weights)
    weights = weights / weights.sum(dim=1, keepdim=True)

    # TODO: calculate attention
    attention = weights @ V
    return attention


if __name__ == "__main__":
    torch.manual_seed(42)
    Q = torch.randn(4, 8)
    K = torch.randn(4, 8)
    V = torch.randn(4, 8)

    output = causal_attention(Q, K, V)
    print(output)

    # TODO: Test that changing only the fourth value vector leaves the
    # first three output rows unchanged.
    V[3,:] = 0
    output = causal_attention(Q, K, V)
    print(output)

    # TODO: Explain why zeroing masked scores before softmax is incorrect.
    # because zero would give e^0 (1) during softmax which is non zero
