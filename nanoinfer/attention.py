import torch

from .config import Qwen3Config
from .norm import rms_norm
from .rope import apply_rope


def causal_mask(seq_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    blocked = torch.full((seq_len, seq_len), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.triu(blocked, diagonal=1)[None, None]


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return x
    batch, n_kv_heads, seq_len, head_dim = x.shape
    expanded = x[:, :, None, :, :].expand(batch, n_kv_heads, n_rep, seq_len, head_dim)
    return expanded.reshape(batch, n_kv_heads * n_rep, seq_len, head_dim)


def attention(
    x: torch.Tensor,
    weights: dict[str, torch.Tensor],
    cfg: Qwen3Config,
    cos: torch.Tensor,
    sin: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, seq_len, _ = x.shape
    head_shape = (batch, seq_len, -1, cfg.head_dim)

    q = (x @ weights["self_attn.q_proj.weight"].T).view(head_shape)
    k = (x @ weights["self_attn.k_proj.weight"].T).view(head_shape)
    v = (x @ weights["self_attn.v_proj.weight"].T).view(head_shape)

    q = rms_norm(q, weights["self_attn.q_norm.weight"], cfg.rms_norm_eps).transpose(1, 2)
    k = rms_norm(k, weights["self_attn.k_norm.weight"], cfg.rms_norm_eps).transpose(1, 2)
    v = v.transpose(1, 2)

    q, k = apply_rope(q, k, cos, sin)

    k = repeat_kv(k, cfg.n_rep)
    v = repeat_kv(v, cfg.n_rep)

    scores = (q @ k.transpose(2, 3)) * cfg.scale
    if mask is not None:
        scores = scores + mask
    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)

    out = (probs @ v).transpose(1, 2).reshape(batch, seq_len, -1)
    return out @ weights["self_attn.o_proj.weight"].T, probs
