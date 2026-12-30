import torch

def bottleneck_block(x: torch.Tensor, W1: torch.Tensor, W2: torch.Tensor, W3: torch.Tensor, Ws: torch.Tensor | None) -> torch.Tensor:
    """
    Returns the bottleneck residual-block output with shape (batch, out_channels) and the dtype of x.
    """
    y1 = x @ W1
    y2 = torch.relu(y1) @ W2
    y3 = torch.relu(y2) @ W3
    if Ws is None :
        s = x
    else :
        s = x @ Ws
    y3 = y3 + s
    return torch.relu(y3)
