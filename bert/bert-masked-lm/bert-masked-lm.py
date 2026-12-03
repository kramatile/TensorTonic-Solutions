import torch

def apply_mlm_mask(token_ids: torch.Tensor, mask_positions: torch.Tensor,
                   replace_probs: torch.Tensor, random_tokens: torch.Tensor,
                   mask_token_id: int = 103) -> dict:
    """
    Returns masked_ids and labels as int64 tensors with the shape of token_ids in a dictionary.
    """
    first_mask = (~mask_positions | (replace_probs >= 0.9)).to(torch.int64) * token_ids
    
    mask_mask = (mask_positions & (replace_probs < 0.8)).to(torch.int64) * mask_token_id
    random_mask = (mask_positions & (replace_probs >= 0.8) & (replace_probs < 0.9)).to(torch.int64) * random_tokens
    labels = ((~mask_positions).to(torch.int64)*-100) + (mask_positions).to(torch.int64)*token_ids 
    return {"masked_ids":first_mask+ mask_mask+random_mask,"labels":labels}
    
    
