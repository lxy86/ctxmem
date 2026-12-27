"""Honest benchmark suite for ctxmem. One command reproduces everything:

    python bench/run_bench.py --model Qwen/Qwen2.5-0.5B-Instruct

Writes raw JSON to results/. Measures, with a full-KV baseline on the
same model/hardware:
  1. state size vs context length (must be flat)
  2. multi-needle verbatim recall (ctxmem / full-KV / no-context)
  3. held-out perplexity (ctxmem vs full-KV vs zero-context)
  4. ingest + query latency, incremental update vs full re-ingest
  5. overflow signal behaviour when needles exceed capacity
"""
from __future__ import annotations

import argparse
import json
import platform
import random
import re
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ctxmem import CtxMem, CtxMemConfig

FILLER = [
    "The committee reviewed the quarterly figures and noted steady progress across all departments.",
    "Maintenance crews inspected the northern section of the line and reported no structural defects.",
    "The annual survey covers soil composition, rainfall patterns, and crop rotation schedules.",
    "Engineers calibrated the sensors before dawn and logged the readings in the shared register.",
    "The archive contains correspondence, invoices, and shipping manifests from the past decade.",
    "Local markets opened higher as traders weighed inventory data against seasonal demand.",
    "The workshop manual describes torque settings, lubrication intervals, and safety checks.",
    "Historians reconstructed the trade route from harbour records and customs declarations.",
]
NAMES = ["Alder", "Bexley", "Corvin", "Dunmore", "Ellery", "Falkner", "Grimsby",
         "Halloway", "Iversen", "Juniper", "Kestrel", "Larkspur", "Meridian",
         "Northgate", "Osmanthus", "Pemberton", "Quillon", "Ravensworth",
         "Stonebridge", "Thistledown", "Umber", "Vantage", "Westbrook", "Yardley"]


def make_context(tok, n_tokens: int, needles: list[tuple[str, str]], seed: int = 7) -> list[int]:
    """Filler text of ~n_tokens with needle facts spread evenly. Returns ids."""
    rng = random.Random(seed)
    needle_texts = [f"The access code for {name} is {code}." for name, code in needles]
    # build filler sentences until token budget, then splice needles evenly
    sents, approx = [], 0
    while approx < n_tokens * 1.25:
        s = rng.choice(FILLER)
        sents.append(s)
        approx += len(s.split()) * 1.4
    if needle_texts:
        step = max(1, len(sents) // (len(needle_texts) + 1))
        for i, nt in enumerate(needle_texts):
            sents.insert(min(len(sents), step * (i + 1)), nt)
    ids = tok(" ".join(sents), add_special_tokens=False)["input_ids"]
    return ids[:n_tokens] if len(ids) > n_tokens else ids


def make_context_real(tok, corpus_ids: list[int], n_tokens: int,
                      needles: list[tuple[str, str]]) -> list[int]:
    """Real-document context: first slice of a real corpus (no repeated
    synthetic filler), needle facts spliced in evenly at token level.
    Total length is exactly n_tokens (corpus slice shrinks to fit)."""
    needle_ids = [tok(f"\nThe access code for {name} is {code}.\n",
                      add_special_tokens=False)["input_ids"]
                  for name, code in needles]
    body_len = n_tokens - sum(len(x) for x in needle_ids)
    if body_len > len(corpus_ids):
        raise ValueError(f"corpus too short: {len(corpus_ids)} < {body_len}")
    body = corpus_ids[:body_len]
    out, prev = [], 0
    for i, nids in enumerate(needle_ids):
        pos = body_len * (i + 1) // (len(needle_ids) + 1)
        out += body[prev:pos] + nids
        prev = pos
    out += body[prev:]
    assert len(out) == n_tokens, len(out)
    return out


def ask(cm: CtxMem, name: str, **kw) -> str:
    prompt = f"Question: What is the access code for {name}?\nAnswer: The access code for {name} is"
    return cm.generate(prompt, max_new_tokens=10, **kw)


def code_in(text: str, code: str) -> bool:
    return code in re.sub(r"\D", "", text)


_FKV_CACHE = {}
_FKV_PREFILL_S = [None]
def full_kv_ask(model, tok, ctx_ids, name):
    """Full-KV baseline: context prefilled once, KV reused per question.
    The cache is cropped back to the context length after each question
    instead of deep-copied per question (deepcopy of a 32k KV cache OOMs
    a 16GB card next to 7B 4-bit weights)."""
    key = (len(ctx_ids), hash(tuple(ctx_ids[:64])))
    dev = next(model.parameters()).device
    if key not in _FKV_CACHE:
        past = None
        _t0 = time.perf_counter()
        with torch.no_grad():
            # 256-token chunks: SDPA materializes a heads x chunk x ctx
            # attention matrix on T4; 1024 x 32k OOMs a 16GB card.
            for i in range(0, len(ctx_ids), 256):
                out = model(input_ids=torch.tensor([ctx_ids[i:i+256]], device=dev),
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
        if dev == "cuda":
            torch.cuda.synchronize()
        _FKV_PREFILL_S[0] = round(time.perf_counter() - _t0, 2)
        _FKV_CACHE.clear()
        _FKV_CACHE[key] = past
    prompt = f"\nQuestion: What is the access code for {name}?\nAnswer: The access code for {name} is"
    pids = tok(prompt, add_special_tokens=False)["input_ids"]
    ids = torch.tensor([pids], device=dev)
    past = _FKV_CACHE[key]
    gen = []
    try:
        with torch.no_grad():
            out = model(input_ids=ids, past_key_values=past, use_cache=True)
            past = out.past_key_values
            nxt = int(out.logits[0, -1].argmax())
            for _ in range(10):
                gen.append(nxt)
                out = model(input_ids=torch.tensor([[nxt]], device=dev),
                            past_key_values=past, use_cache=True)
                past = out.past_key_values
                nxt = int(out.logits[0, -1].argmax())
    finally:
        if hasattr(past, "crop") and hasattr(past, "get_seq_length"):
            excess = past.get_seq_length() - len(ctx_ids)
            if excess > 0:
                past.crop(-excess)
        _FKV_CACHE[key] = past
    return tok.decode(gen, skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--dtype", default="bfloat16", choices=["float32", "bfloat16", "float16"])
    ap.add_argument("--lengths", default="4096,8192,16384,32768")
    ap.add_argument("--needles", type=int, default=8)
    ap.add_argument("--retained-budget", type=int, default=2048)
    ap.add_argument("--lora-rank", type=int, default=8)
    ap.add_argument("--chunk", type=int, default=512)
    ap.add_argument("--out", default=None)
    ap.add_argument("--span-radius", type=int, default=16)
    ap.add_argument("--retain-base", action="store_true")
    ap.add_argument("--ttt-lr", type=float, default=1e-3)
    ap.add_argument("--quantile", type=float, default=0.95)
    ap.add_argument("--load-4bit", action="store_true")
    ap.add_argument("--corpus-file", default=None,
                    help="real-document text file; replaces synthetic filler")
    ap.add_argument("--corpus-note", default="",
                    help="source/license note recorded in results JSON")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = getattr(torch, args.dtype)
    tok = AutoTokenizer.from_pretrained(args.model)
    if args.load_4bit:
        from transformers import BitsAndBytesConfig
        qc = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=dtype,
                                bnb_4bit_quant_type="nf4")
        model = AutoModelForCausalLM.from_pretrained(args.model, quantization_config=qc,
                                                     device_map=device)
    else:
        model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(device)
    model.eval()
    rng = random.Random(42)
    needles = [(NAMES[i], f"{rng.randrange(100000, 999999)}") for i in range(args.needles)]

    results = {
        "model": args.model, "dtype": args.dtype, "load_4bit": args.load_4bit, "device": device,
        "hardware": platform.processor() or platform.machine(),
        "torch_threads": torch.get_num_threads(),
        "config": {"retained_budget": args.retained_budget, "lora_rank": args.lora_rank, "span_radius": args.span_radius, "retain_base_model": args.retain_base, "ttt_lr": args.ttt_lr, "salience_quantile": args.quantile, "retention": "v2-nms-neardup-density-rareboost-separator"},
        "needles": needles, "runs": [],
    }
    if device == "cuda":
        results["gpu"] = torch.cuda.get_device_name(0)
        results["gpu_total_gib"] = round(
            torch.cuda.get_device_properties(0).total_memory / 1073741824, 2)
    corpus_ids = None
    if args.corpus_file:
        import hashlib
        raw = Path(args.corpus_file).read_bytes()
        corpus_ids = tok(raw.decode("utf-8", "replace"),
                         add_special_tokens=False)["input_ids"]
        results["corpus"] = {"file": args.corpus_file, "note": args.corpus_note,
                             "bytes": len(raw), "tokens": len(corpus_ids),
                             "sha256": hashlib.sha256(raw).hexdigest()}

    for n in [int(x) for x in args.lengths.split(",")]:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        _FKV_PREFILL_S[0] = None
        ctx = (make_context_real(tok, corpus_ids, n, needles) if corpus_ids
               else make_context(tok, n, needles))
        cfg = CtxMemConfig(retained_budget=args.retained_budget, lora_rank=args.lora_rank, chunk_tokens=args.chunk, span_radius=args.span_radius, retain_base_model=args.retain_base, ttt_lr=args.ttt_lr, salience_quantile=args.quantile)
        cm = CtxMem(model, tok, cfg)
        t0 = time.perf_counter()
        ing = cm.ingest_ids(ctx)
        if device == "cuda":
            torch.cuda.synchronize()
        ingest_s = time.perf_counter() - t0
        state = cm.state_bytes()

        # recall: ctxmem, ablations, full-KV, no-context
        rec = {"ctxmem": 0, "retained_only": 0, "lora_only": 0, "full_kv": 0, "no_context": 0}
        answers = {}
        t0 = time.perf_counter()
        for name, code in needles:
            a = ask(cm, name)
            answers[name] = a.strip()
            rec["ctxmem"] += code_in(a, code)
            rec["retained_only"] += code_in(ask(cm, name, use_lora=False), code)
            rec["lora_only"] += code_in(ask(cm, name, use_retained=False), code)
        if device == "cuda":
            torch.cuda.synchronize()
        query_s = (time.perf_counter() - t0) / (3 * len(needles))
        if device == "cuda":
            torch.cuda.empty_cache()
        for name, code in needles:
            rec["full_kv"] += code_in(full_kv_ask(model, tok, ctx, name), code)
            rec["no_context"] += code_in(ask(cm, name, use_retained=False, use_lora=False), code)

        # held-out perplexity on a fresh filler paragraph
        held = ("Photosynthesis converts sunlight, water, and carbon dioxide into "
                "oxygen and glucose. The light-dependent reactions split water "
                "molecules in the thylakoid membrane, releasing electrons that "
                "drive ATP synthesis through a proton gradient.")
        ppl = {"ctxmem": cm.perplexity(held),
               "retained_only": cm.perplexity(held, use_lora=False),
               "lora_only": cm.perplexity(held, use_retained=False),
               "zero_context": cm.perplexity(held, use_retained=False, use_lora=False)}

        # incremental update: ingest one extra chunk vs re-ingesting everything
        extra = make_context(tok, 512, [("Zanzibar", "481516")], seed=99)
        t0 = time.perf_counter(); cm.ingest_ids(extra); upd_s = time.perf_counter() - t0
        upd_recall = code_in(ask(cm, "Zanzibar"), "481516")

        run = {
            "cuda_peak_gib": round(torch.cuda.max_memory_allocated()/1073741824,2) if device=="cuda" else None,
            "context_tokens": len(ctx), "state_bytes": state,
            "state_mib": round(state / 1048576, 4),
            "retained_tokens": len(cm.retained_ids),
            "ingest_s": round(ingest_s, 2), "ingest_tok_s": round(len(ctx) / ingest_s),
            "query_s_mean": round(query_s, 3),
            "full_kv_prefill_s": _FKV_PREFILL_S[0],
            "recall": {k: f"{v}/{len(needles)}" for k, v in rec.items()},
            "answers": answers,
            "perplexity": {k: round(v, 3) for k, v in ppl.items()},
            "overflow": {"overflowed": cm.overflow.overflowed,
                         "salient_total": cm.overflow.salient_total,
                         "salient_evicted": cm.overflow.salient_evicted,
                         "evict_ratio": round(cm.overflow.evict_ratio, 3)},
            "incremental_update_s": round(upd_s, 2),
            "incremental_recall": bool(upd_recall),
            "full_reingest_s": round(ingest_s, 2),
        }
        results["runs"].append(run)
        print(json.dumps(run, indent=1), flush=True)
        out = Path(args.out) if args.out else Path("results") / f"bench-{args.model.split('/')[-1]}-{device}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=1))

    out = Path(args.out) if args.out else Path("results") / f"bench-{args.model.split('/')[-1]}-{device}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()
