import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: Path) -> "Qwen3Config":
        raw = json.loads(Path(path).read_text())
        names = list(cls.__dataclass_fields__)
        missing = [name for name in names if name not in raw]
        if missing:
            raise ValueError(f"{path} is missing required keys: {missing}")

        values = {name: raw[name] for name in names}
        values["rms_norm_eps"] = float(values["rms_norm_eps"])
        values["rope_theta"] = float(values["rope_theta"])
        return cls(**values)

    @property
    def q_size(self) -> int:
        return self.num_attention_heads * self.head_dim

    @property
    def kv_size(self) -> int:
        return self.num_key_value_heads * self.head_dim

    @property
    def n_rep(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def scale(self) -> float:
        return self.head_dim**-0.5
