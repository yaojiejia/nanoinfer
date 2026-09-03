import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_DIR = Path("weights/qwen3-0.6b")
OUT_PATH = Path("reference.pt")
PROMPT = "I am a student from New York University."
MAX_NEW_TOKENS = 20


def main() -> None:
    config = json.loads((MODEL_DIR / "config.json").read_text())

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)
    ids = tokenizer(PROMPT, return_tensors="pt").input_ids

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_DIR,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model.eval()

    with torch.no_grad():
        out = model(
            ids,
            use_cache=False,
            output_hidden_states=True,
            output_attentions=True,
        )

    with torch.no_grad():
        greedy_ids = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=MAX_NEW_TOKENS,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    embed = model.model.embed_tokens.weight
    seq = ids.shape[1]
    with torch.no_grad():
        hidden_0_is_embed = torch.equal(out.hidden_states[0], model.model.embed_tokens(ids))
        hidden_last_is_post_norm = torch.allclose(out.logits, out.hidden_states[-1] @ embed.T, atol=1e-4)
    future = torch.triu(torch.ones(seq, seq, dtype=torch.bool), diagonal=1)

    print(f"head tied to embed   : {model.lm_head.weight.data_ptr() == embed.data_ptr()}")
    print(f"n hidden states      : {len(out.hidden_states)} (expect {config['num_hidden_layers'] + 1})")
    print(f"hidden[0] is embed   : {hidden_0_is_embed}")
    print(f"hidden[-1] post-norm : {hidden_last_is_post_norm}")
    print(f"attn rows sum to 1   : {torch.allclose(out.attentions[0].sum(-1), torch.ones(1))}")
    print(f"attn is causal       : {out.attentions[0][..., future].abs().max().item() == 0.0}")
    print(f"seq_len collides dim : {seq in {8, 16, 64, 128, 1024, 2048, 3072}}")
    print()

    torch.save(
        {
            "prompt": PROMPT,
            "input_ids": ids,
            "logits": out.logits,
            "hidden_states": [h.contiguous() for h in out.hidden_states],
            "attentions": [a.contiguous() for a in out.attentions],
            "greedy_ids": greedy_ids,
            "config": config,
        },
        OUT_PATH,
    )

    print(f"prompt      : {PROMPT!r}")
    print(f"input_ids   : {ids.shape[1]} tokens -> {ids[0].tolist()}")
    print(f"hidden      : {len(out.hidden_states)} x {tuple(out.hidden_states[0].shape)}")
    print(f"attentions  : {len(out.attentions)} x {tuple(out.attentions[0].shape)}")
    print(f"logits      : {tuple(out.logits.shape)}  argmax(last)={out.logits[0, -1].argmax().item()}")
    print(f"next token  : {tokenizer.decode(out.logits[0, -1].argmax())!r}")
    print(f"greedy ids  : {greedy_ids.shape[1] - ids.shape[1]} new -> {greedy_ids[0, ids.shape[1]:].tolist()}")
    print(f"greedy text : {tokenizer.decode(greedy_ids[0, ids.shape[1]:])!r}")
    print(f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
