from pathlib import Path

import pytest
import torch

from nanoinfer.config import Qwen3Config
from nanoinfer.loader import load_weights
from nanoinfer.model import generate

MODEL_DIR = Path("weights/qwen3-0.6b")
WEIGHTS_PATH = MODEL_DIR / "model.safetensors"


@pytest.fixture(scope="module")
def cfg() -> Qwen3Config:
    return Qwen3Config.from_json(MODEL_DIR / "config.json")


@pytest.fixture(scope="module")
def reference():
    ref = torch.load("reference.pt", weights_only=False)
    if "greedy_ids" not in ref:
        pytest.skip("reference.pt has no greedy_ids, re-run dump_reference.py")
    return ref


@pytest.fixture(scope="module")
def new_tokens(reference) -> int:
    return reference["greedy_ids"].shape[1] - reference["input_ids"].shape[1]


def test_greedy_matches_transformers(cfg, reference, new_tokens):
    weights = load_weights(WEIGHTS_PATH, cfg)
    out = generate(reference["input_ids"], weights, cfg, new_tokens)

    assert torch.equal(out, reference["greedy_ids"])


def test_greedy_matches_transformers_in_bf16(cfg, reference, new_tokens):
    weights = load_weights(WEIGHTS_PATH, cfg, dtype=torch.bfloat16)
    out = generate(reference["input_ids"], weights, cfg, new_tokens)

    assert torch.equal(out, reference["greedy_ids"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires a gpu")
def test_greedy_matches_transformers_on_gpu(cfg, reference, new_tokens):
    weights = load_weights(WEIGHTS_PATH, cfg, dtype=torch.bfloat16, device="cuda")
    out = generate(reference["input_ids"].cuda(), weights, cfg, new_tokens)

    assert torch.equal(out.cpu(), reference["greedy_ids"])


def test_stops_at_eos(cfg, reference):
    weights = load_weights(WEIGHTS_PATH, cfg)
    first_token = reference["greedy_ids"][0, reference["input_ids"].shape[1]].item()
    out = generate(reference["input_ids"], weights, cfg, 5, eos_token_id=first_token)

    assert out.shape[1] == reference["input_ids"].shape[1] + 1
    assert out[0, -1].item() == first_token
