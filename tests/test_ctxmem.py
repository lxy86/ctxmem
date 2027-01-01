"""Unit tests that do not need a downloaded model (tiny random model)."""
import json
import sys
from pathlib import Path

import pytest
import torch
from transformers import AutoConfig, AutoModelForCausalLM

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import ctxmem
from ctxmem import CtxMem, CtxMemConfig, inspect_state
from ctxmem.cli import main as cli_main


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


# ---------- v0.2.0: file persistence, context manager, CLI ----------

def test_save_load_file_roundtrip_and_context_manager(tmp_path):
    torch.manual_seed(3)
    path = tmp_path / "sub" / "memory.ctxmem"
    with CtxMem(tiny_model(), FakeTok(),
                CtxMemConfig(retained_budget=256, chunk_tokens=256)) as cm:
        cm.ingest_ids([int(x) for x in torch.randint(1, 500, (4096,))])
        n = cm.save(path)
        assert n == cm.state_bytes() == path.stat().st_size
        retained, overflow = list(cm.retained_ids), cm.overflow
        # no temp file left behind by the atomic write
        assert [p.name for p in path.parent.iterdir()] == ["memory.ctxmem"]
    # context-manager exit freed the prefix cache but kept the memory
    assert cm._prefix_cache == {}
    assert cm.retained_ids == retained

    cm2 = CtxMem.from_state(tiny_model(), FakeTok(), path,
                            CtxMemConfig(retained_budget=256))
    assert cm2.retained_ids == retained
    assert cm2.state_bytes() == n
    assert cm2.overflow.salient_total == overflow.salient_total
    assert cm2.overflow.salient_evicted == overflow.salient_evicted
    # instance load() returns self and restores the same state
    cm3 = CtxMem(tiny_model(), FakeTok(), CtxMemConfig(retained_budget=256))
    assert cm3.load(path) is cm3
    assert cm3.retained_ids == retained


def test_state_info_and_reset():
    torch.manual_seed(4)
    cm = CtxMem(tiny_model(), FakeTok(),
                CtxMemConfig(retained_budget=128, chunk_tokens=256))
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (2048,))])
    info = cm.state_info()
    assert info["state_bytes"] == cm.state_bytes()
    assert info["retained_tokens"] == len(cm.retained_ids) <= 128
    assert info["retained_budget"] == 128
    assert info["tokens_ingested"] == 2048
    assert info["lora_matrices"] == len(cm.loras) > 0
    assert 0.0 <= info["evict_ratio"] <= 1.0

    cm.reset()
    assert cm.retained_ids == []
    assert cm.tokens_ingested == 0
    assert cm.overflow.overflowed is False
    assert all(float(l.lora_B.detach().abs().max()) == 0.0 for l in cm.loras.values())
    # reusable after reset, state size unchanged (fixed-size by construction)
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (1024,))])
    assert cm.state_bytes() == info["state_bytes"]
    cm.close()
    cm.close()  # idempotent


def test_load_state_rejects_garbage_and_mismatch(tmp_path):
    cm = CtxMem(tiny_model(), FakeTok(), CtxMemConfig(retained_budget=64))
    with pytest.raises(ValueError, match="bad magic"):
        cm.load_state(b"not a ctxmem state at all........")
    good = cm.serialize()
    with pytest.raises(ValueError, match="truncated"):
        cm.load_state(good[: len(good) // 2])
    with pytest.raises(ValueError, match="bad magic"):
        inspect_state(b"XXXXX" + good[5:])
    # a state from a different retained budget still loads (budget is in
    # the file), but a different LoRA rank must be rejected, not asserted
    other = CtxMem(tiny_model(), FakeTok(),
                   CtxMemConfig(retained_budget=64, lora_rank=4))
    with pytest.raises(ValueError, match="LoRA"):
        cm.load_state(other.serialize())


def test_inspect_state_and_cli(tmp_path, capsys):
    torch.manual_seed(5)
    cm = CtxMem(tiny_model(), FakeTok(),
                CtxMemConfig(retained_budget=256, chunk_tokens=256))
    cm.ingest_ids([int(x) for x in torch.randint(1, 500, (2048,))])
    path = tmp_path / "m.ctxmem"
    cm.save(path)

    info = inspect_state(path.read_bytes())
    assert info["format"] == "CTXM1"
    assert info["state_bytes"] == cm.state_bytes()
    assert info["retained_tokens"] == len(cm.retained_ids)
    assert info["retained_budget"] == 256
    assert info["lora_matrices"] == len(cm.loras)

    assert cli_main(["inspect", str(path)]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["retained_budget"] == 256

    bad = tmp_path / "bad.ctxmem"
    bad.write_bytes(b"junk")
    assert cli_main(["inspect", str(bad)]) == 2

    # --tiny demo: no download, random weights, must run end to end
    assert cli_main(["demo", "--tiny", "--budget", "256",
                     "--max-new-tokens", "4",
                     "--save-state", str(tmp_path / "demo.ctxmem")]) == 0
    out = capsys.readouterr().out
    assert "smoke test" in out and "state:" in out
    assert (tmp_path / "demo.ctxmem").stat().st_size > 0


def test_version_matches_pyproject():
    pyproject = (Path(__file__).resolve().parents[1] / "pyproject.toml").read_text()
    assert f'version = "{ctxmem.__version__}"' in pyproject
    assert ctxmem.__version__ == "0.2.0"
