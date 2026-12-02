import torch

#def tanh(tensor : torch.Tensor) -> torch.Tensor :
#    return (torch.exp(tensor) - torch.exp(-tensor))/(torch.exp(tensor) + torch.exp(-tensor))

def bert_pooler(hidden_states: torch.Tensor, W_pool: torch.Tensor,
                b_pool: torch.Tensor) -> torch.Tensor:
    """
    Returns the pooled states with shape (B, D) and the dtype of hidden_states.
    """
    h_0 = hidden_states[:,0,:]
    return torch.tanh(h_0 @ W_pool + b_pool)
