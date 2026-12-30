import torch

def identity_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor) -> torch.Tensor:
    """
    Returns the identity residual-block output with the shape and dtype of x.
    """
    h = torch.nn.ReLU()(x @ W1.T)
    F = h @ W2.T
    y = torch.nn.ReLU()(F + x)
    return y