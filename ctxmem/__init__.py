"""ctxmem: fixed-size long-context memory for local LLMs.

Compresses a long context into a fixed-size state:
  1. a small LoRA adapter updated online (test-time training, 1 gradient
     step per chunk) over a frozen base model, stored INT8;
  2. a bounded set of high-surprisal ("salient") tokens retained verbatim
     and re-prefilled at query time;
  3. an explicit overflow signal when salient content exceeds the budget,
     so callers can fall back to full-context retrieval instead of
     silently getting a wrong answer.

State size is independent of context length by construction.
MIT licensed. Independent implementation.
"""
from ._version import __version__

__all__ = ["CtxMem", "CtxMemConfig", "OverflowSignal", "inspect_state",
           "__version__"]

_LAZY = {"CtxMem", "CtxMemConfig", "OverflowSignal", "inspect_state"}


def __getattr__(name):
    # Lazy (PEP 562): importing ctxmem.cli for `--version`/`inspect`
    # must not drag in torch via .core.
    if name in _LAZY:
        from . import core

        return getattr(core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
