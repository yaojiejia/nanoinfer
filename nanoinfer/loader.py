from pathlib import Path

import torch
from safetensors import safe_open

from .config import Qwen3Config


def layer_shapes(cfg: Qwen3Config) -> dict[str, tuple[int, ...]]:
    return {
        "input_layernorm.weight": (cfg.hidden_size,),
        "post_attention_layernorm.weight": (cfg.hidden_size,),
        "self_attn.q_proj.weight": (cfg.q_size, cfg.hidden_size),
        "self_attn.k_proj.weight": (cfg.kv_size, cfg.hidden_size),
        "self_attn.v_proj.weight": (cfg.kv_size, cfg.hidden_size),
        "self_attn.o_proj.weight": (cfg.hidden_size, cfg.q_size),
        "self_attn.q_norm.weight": (cfg.head_dim,),
        "self_attn.k_norm.weight": (cfg.head_dim,),
        "mlp.gate_proj.weight": (cfg.intermediate_size, cfg.hidden_size),
        "mlp.up_proj.weight": (cfg.intermediate_size, cfg.hidden_size),
        "mlp.down_proj.weight": (cfg.hidden_size, cfg.intermediate_size),
    }


def expected_shapes(cfg: Qwen3Config) -> dict[str, tuple[int, ...]]:
    shapes: dict[str, tuple[int, ...]] = {
        "model.embed_tokens.weight": (cfg.vocab_size, cfg.hidden_size),
        "model.norm.weight": (cfg.hidden_size,),
    }
    if cfg.tie_word_embeddings:
        shapes["lm_head.weight"] = (cfg.vocab_size, cfg.hidden_size)

    per_layer = layer_shapes(cfg)
    for i in range(cfg.num_hidden_layers):
        for suffix, shape in per_layer.items():
            shapes[f"model.layers.{i}.{suffix}"] = shape
    return shapes


def expected_keys(cfg: Qwen3Config) -> set[str]:
    return set(expected_shapes(cfg))


def layer_weights(weights: dict[str, torch.Tensor], index: int) -> dict[str, torch.Tensor]:
    prefix = f"model.layers.{index}."
    return {name[len(prefix) :]: tensor for name, tensor in weights.items() if name.startswith(prefix)}


def load_weights(
    path: Path,
    cfg: Qwen3Config,
    dtype: torch.dtype = torch.float32,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    shapes = expected_shapes(cfg)
    expected = set(shapes)

    with safe_open(Path(path), framework="pt", device=str(device)) as f:
        actual = set(f.keys())
        if actual != expected:
            raise ValueError(
                f"key set mismatch: missing={sorted(expected - actual)} "
                f"unexpected={sorted(actual - expected)}"
            )
        found = {name: tuple(f.get_slice(name).get_shape()) for name in shapes}
        wrong = [(name, found[name], shapes[name]) for name in shapes if found[name] != shapes[name]]
        if wrong:
            raise ValueError(f"shape mismatch (name, got, expected): {wrong}")

        weights = {name: f.get_tensor(name).to(dtype) for name in shapes}

    if cfg.tie_word_embeddings:
        head = weights.pop("lm_head.weight")
        if not torch.equal(head, weights["model.embed_tokens.weight"]):
            raise ValueError("tie_word_embeddings is true but lm_head.weight differs from embed_tokens.weight")

    return weights
