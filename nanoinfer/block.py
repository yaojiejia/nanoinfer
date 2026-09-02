import torch

from .attention import attention
from .config import Qwen3Config
from .mlp import swiglu_mlp
from .norm import rms_norm


def decoder_layer(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    cfg: Qwen3Config,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    normed = rms_norm(x, weights["input_layernorm.weight"], cfg.rms_norm_eps)
    attn_out, _ = attention(normed, weights, cfg, cos, sin, mask)
    x = x + attn_out

    normed = rms_norm(x, weights["post_attention_layernorm.weight"], cfg.rms_norm_eps)
    mlp_out = swiglu_mlp(
        normed,
        weights["mlp.gate_proj.weight"],
        weights["mlp.up_proj.weight"],
        weights["mlp.down_proj.weight"],
    )
    return x + mlp_out
