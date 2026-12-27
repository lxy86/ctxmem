"""Unit tests that do not need a downloaded model (tiny random model)."""
import sys
from pathlib import Path

import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctxmem import CtxMem, CtxMemConfig


class FakeTok:
    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % 200) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + (int(i) % 90)) for i in ids)


def tiny_model():
    cfg = AutoConfig.from_pretrained("Qwen/Qwen2.5-0.5B-Instruct")
    cfg.num_hidden_layers = 2
    cfg.hidden_size = 128
    cfg.intermediate_size = 256
    cfg.num_attention_heads = 4
    cfg.num_key_value_heads = 2
    cfg.vocab_size = 512
    return AutoModelForCausalLM.from_config(cfg)


def test_state_size_flat_and_roundtrip():
    torch.manual_seed(0)
    cm = CtxMem(tiny_model(), FakeTok(), CtxMemConfig(retained_budget=256, chunk_tokens=256))
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (2048,))])
    s1 = cm.state_bytes()
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (8192,))])
    s2 = cm.state_bytes()
    assert s1 == s2, f"state grew: {s1} -> {s2}"
    assert len(cm.retained_ids) <= 256
    # serialize / load roundtrip preserves retained tokens and size
    data = cm.serialize()
    cm2 = CtxMem(tiny_model(), FakeTok(), CtxMemConfig(retained_budget=256))
    cm2.load_state(data)
    assert cm2.retained_ids == cm.retained_ids
    assert cm2.state_bytes() == s2


def test_overflow_signal():
    torch.manual_seed(1)
    cm = CtxMem(tiny_model(), FakeTok(),
                CtxMemConfig(retained_budget=64, chunk_tokens=256))
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (8192,))])
    assert cm.overflow.salient_evicted > 0
    assert cm.overflow.overflowed is True


def test_generate_runs():
    torch.manual_seed(2)
    cm = CtxMem(tiny_model(), FakeTok(), CtxMemConfig(chunk_tokens=256))
    cm.ingest_text("hello world " * 100)
    out = cm.generate("hello", max_new_tokens=4)
    assert isinstance(out, str)
