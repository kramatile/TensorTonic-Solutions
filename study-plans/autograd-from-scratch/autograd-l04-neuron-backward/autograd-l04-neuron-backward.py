import torch

def neuron_backward(inputs: torch.Tensor, weights: torch.Tensor, bias: torch.Tensor, upstream_gradient: torch.Tensor) -> tuple:
    """
    Returns a tuple of tensors: output, input gradients, weight gradients, bias gradient.
    """
    a = weights@inputs + bias 
    y = torch.tanh(a)
    omega = upstream_gradient*(1 - y.square())
    g_x = omega * weights
    g_w = omega * inputs
    g_b = omega 
    return (y, g_x, g_w, g_b)
