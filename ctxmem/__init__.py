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
from .core import CtxMem, CtxMemConfig, OverflowSignal

__all__ = ["CtxMem", "CtxMemConfig", "OverflowSignal"]
__version__ = "0.1.0"
