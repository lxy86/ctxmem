"""Command-line interface: ``ctxmem demo`` / ``python -m ctxmem demo``.

Subcommands:
  demo     one-click CPU demo: ingest a needle-in-filler document into a
           small model, print the fixed state size / overflow signal,
           then query it. ``--tiny`` runs a no-download random-weight
           smoke test instead (output is gibberish by construction; it
           only proves the pipeline runs).
  inspect  parse a saved state file's header without loading a model.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

# NB: no torch / .core import at module level, so `ctxmem --version`
# and `ctxmem inspect` work without torch installed.
from ._version import __version__
from .statefile import inspect_state

_FILLER = [
    "The quarterly maintenance log records routine inspections of the "
    "cooling loop, the backup generator, and the access road. Technicians "
    "noted normal readings across all monitored channels and filed the "
    "report without exceptions. ",
    "Harbour weather bulletins describe light winds over the bay, with "
    "ferry services running on their usual timetable and visibility "
    "reported as good along the coastal route throughout the morning. ",
    "The library reading room extended its opening hours for the winter "
    "term, adding evening sessions on weekdays and a quiet study area "
    "for students preparing for their final examinations. ",
    "Garden volunteers pruned the hedges along the northern fence, "
    "repaired the irrigation lines, and planted rows of herbs in the "
    "raised beds near the greenhouse entrance. ",
    "The town council reviewed the annual budget for road resurfacing, "
    "street lighting repairs, and the maintenance of public parks, "
    "then adjourned until the following month. ",
    "Bakers at the morning market sold sourdough loaves, fruit tarts, "
    "and honey from local farms, while the coffee stall reported its "
    "busiest Saturday of the season so far. ",
]
_NEEDLES = [
    "The vault access code is 731942.",
    "The calibration certificate number is CAL-8841-Z.",
    "The spare transformer is stored in warehouse bay 17.",
]


def demo_document(repeats: int = 36) -> str:
    """Needle-in-filler document used by the demo (also importable)."""
    parts, needle_at = [], {5: 0, repeats // 2: 1, repeats - 6: 2}
    for i in range(repeats):
        parts.append(_FILLER[i % len(_FILLER)])
        if i in needle_at:
            parts.append(_NEEDLES[needle_at[i]] + " ")
    return "".join(parts)


class _CharTok:
    """Char-level tokenizer for the --tiny smoke test (no download)."""

    eos_token_id = 0

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [1 + (ord(c) % 200) for c in text]}

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(32 + (int(i) % 90)) for i in ids)

    def convert_ids_to_tokens(self, ids):
        return [self.decode([i]) for i in ids]


def _tiny_model():
    from transformers import AutoModelForCausalLM, Qwen2Config

    cfg = Qwen2Config(
        num_hidden_layers=2, hidden_size=128, intermediate_size=256,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=512,
    )
    return AutoModelForCausalLM.from_config(cfg)


def _cmd_demo(args) -> int:
    import torch

    from .core import CtxMem, CtxMemConfig

    if args.tiny:
        print("ctxmem demo (--tiny: random weights, smoke test only, "
              "generated text is meaningless)")
        model, tok = _tiny_model(), _CharTok()
        cfg = CtxMemConfig(retained_budget=args.budget, chunk_tokens=256)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        print(f"ctxmem demo: loading {args.model} on {args.device} ...")
        tok = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(
            args.model, dtype=torch.bfloat16).to(args.device)
        cfg = CtxMemConfig(retained_budget=args.budget)

    doc = demo_document()
    with CtxMem(model, tok, cfg) as cm:
        t0 = time.perf_counter()
        stats = cm.ingest_text(doc)
        print(f"ingested ~{cm.tokens_ingested} tokens in "
              f"{time.perf_counter() - t0:.1f}s "
              f"(mean chunk loss {stats['mean_loss']})")
        info = cm.state_info()
        print("state:", json.dumps(info))
        if info["overflowed"]:
            print("WARNING: overflow signal fired - salient content "
                  "exceeded the retained budget; fall back to "
                  "full-context retrieval for facts not shown below.")
        for q in ("Question: What is the vault access code? Answer:",
                  "Question: What is the calibration certificate number? Answer:"):
            print(q, repr(cm.generate(q, max_new_tokens=args.max_new_tokens)))
        if args.save_state:
            n = cm.save(args.save_state)
            print(f"saved state to {args.save_state} ({n} bytes); "
                  f"inspect it with: ctxmem inspect {args.save_state}")
    return 0


def _cmd_inspect(args) -> int:
    data = Path(args.state).read_bytes()
    try:
        info = inspect_state(data)
    except ValueError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    shapes = info.pop("lora_shapes")
    info["lora_shape_kinds"] = sorted({tuple(s) for s in shapes})
    print(json.dumps(info, indent=2, default=list))
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="ctxmem",
        description="Fixed-size long-context memory for local LLMs.")
    p.add_argument("--version", action="version",
                   version=f"ctxmem {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    d = sub.add_parser("demo", help="one-click CPU demo (needle in filler)")
    d.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct",
                   help="HF model id (default: %(default)s, CPU-sized)")
    d.add_argument("--device", default="cpu", help="cpu (default) or cuda")
    d.add_argument("--budget", type=int, default=2048,
                   help="retained-token budget (default: %(default)s)")
    d.add_argument("--max-new-tokens", type=int, default=16)
    d.add_argument("--save-state", metavar="PATH",
                   help="also save the memory state to PATH")
    d.add_argument("--tiny", action="store_true",
                   help="no-download random-weight smoke test")
    d.set_defaults(func=_cmd_demo)

    i = sub.add_parser("inspect", help="inspect a saved state file")
    i.add_argument("state", help="path to a state file from CtxMem.save()")
    i.set_defaults(func=_cmd_inspect)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
