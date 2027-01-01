import torch

def mlp_forward(inputs: torch.Tensor, weights: list[torch.Tensor], biases: list[torch.Tensor]) -> tuple:
    """
    Returns the final output tensor and a list of layer-output tensors.
    """
    h = inputs
    results = []
    for w, b in zip(weights, biases):
        a = w @ h + b 
        h = torch.tanh(a)
        results.append(h)
    return (h, results)
