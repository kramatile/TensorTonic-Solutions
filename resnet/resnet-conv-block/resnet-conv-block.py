import torch

def conv_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, Ws: torch.Tensor) -> torch.Tensor:
    """
    Returns the projection residual-block output with shape (batch, out_channels) and the dtype of x.
    """
    h = torch.nn.ReLU()(x@W1)
    z = h @ W2
    s = x @ Ws
    return torch.nn.ReLU()(z + s)
