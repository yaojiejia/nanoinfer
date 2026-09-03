import torch

from .attention import causal_mask
from .block import decoder_layer
from .config import Qwen3Config
from .loader import layer_weights
from .norm import rms_norm
from .rope import rope_tables


def forward(
    input_ids: torch.Tensor,
    weights: dict[str, torch.Tensor],
    cfg: Qwen3Config,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    embed = weights["model.embed_tokens.weight"]
    x = embed[input_ids]

    seq_len = input_ids.shape[1]
    position_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0)
    cos, sin = rope_tables(position_ids, cfg.head_dim, cfg.rope_theta, x.dtype)
    mask = causal_mask(seq_len, x.dtype, x.device)

    hidden_states = [x]
    for index in range(cfg.num_hidden_layers):
        x = decoder_layer(x, layer_weights(weights, index), cfg, cos, sin, mask)
        hidden_states.append(x)

    hidden_states[-1] = rms_norm(x, weights["model.norm.weight"], cfg.rms_norm_eps)
    logits = hidden_states[-1] @ embed.T
    return logits, hidden_states


def generate(
    input_ids: torch.Tensor,
    weights: dict[str, torch.Tensor],
    cfg: Qwen3Config,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> torch.Tensor:
    if input_ids.shape[0] != 1:
        raise ValueError(f"greedy decode expects batch size 1, got {input_ids.shape[0]}")

    ids = input_ids
    for _ in range(max_new_tokens):
        logits, _ = forward(ids, weights, cfg)
        next_id = logits[0, -1].float().argmax().view(1, 1)
        ids = torch.cat([ids, next_id.to(ids.dtype)], dim=1)
        if next_id.item() == eos_token_id:
            break
    return ids
