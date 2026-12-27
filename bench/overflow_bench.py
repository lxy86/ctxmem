"""Overflow behaviour: needle count vs retained budget.

    python bench/overflow_bench.py
"""
import json
import random
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctxmem import CtxMem, CtxMemConfig
from run_bench import NAMES, ask, code_in, make_context


def main():
    model_name = "Qwen/Qwen2.5-0.5B-Instruct"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=torch.bfloat16).to(device)
    model.eval()
    rng = random.Random(123)
    all_needles = [(NAMES[i], f"{rng.randrange(100000, 999999)}") for i in range(24)]
    out = {"model": model_name, "device": device, "runs": []}
    for n_needles, budget in [(4, 1024), (12, 1024), (24, 1024), (24, 256)]:
        needles = all_needles[:n_needles]
        ctx = make_context(tok, 8192, needles, seed=11)
        cm = CtxMem(model, tok, CtxMemConfig(retained_budget=budget, retain_base_model=True))
        t0 = time.perf_counter(); cm.ingest_ids(ctx); ing = time.perf_counter() - t0
        hits = sum(code_in(ask(cm, name), code) for name, code in needles)
        run = {"needles": n_needles, "budget": budget, "context_tokens": len(ctx),
               "state_bytes": cm.state_bytes(), "ingest_s": round(ing, 1),
               "recall": f"{hits}/{n_needles}",
               "overflowed": cm.overflow.overflowed,
               "evict_ratio": round(cm.overflow.evict_ratio, 3)}
        out["runs"].append(run)
        print(json.dumps(run))
    Path("results").mkdir(exist_ok=True)
    Path("results/overflow-Qwen2.5-0.5B-Instruct-cpu.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
