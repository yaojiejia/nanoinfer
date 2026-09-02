import torch
import torch.nn.functional as F


def swiglu_mlp(
    x: torch.Tensor,
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> torch.Tensor:
    gate = F.silu(x @ gate_weight.T)
    up = x @ up_weight.T
    return (gate * up) @ down_weight.T
