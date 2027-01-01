# Changelog

## 0.2.0 — 2027-01-01

Usability release; the memory algorithm and all measured numbers are
unchanged from 0.1.0 (no new benchmark claims).

- **pip-installable packaging**: full project metadata (README, keywords,
  classifiers, URLs), a `ctxmem` console script, and `python -m ctxmem`.
  Verified with a clean-venv `pip install .` + entry-point run.
- **CLI**: `ctxmem demo` — one-click CPU demo (needle-in-filler ingest,
  fixed state size, overflow signal, query; `--tiny` for a no-download
  smoke test, `--save-state PATH` to persist). `ctxmem inspect STATE`
  parses a saved state's header without loading a model.
- **API**: `CtxMem.save(path)` / `load(path)` / `CtxMem.from_state(...)`
  file persistence (atomic write), context-manager support
  (`with CtxMem(...) as cm:` frees the cached prefix KV on exit),
  `close()`, `reset()` (forget everything, reuse the instance), and
  `state_info()` for logging.
- **Hardening**: `load_state` validates magic/truncation/LoRA layout and
  raises `ValueError` instead of bare `assert` (which `python -O`
  strips); loading now clears the stale retained-prefix KV cache.
- `examples/quickstart.py` added; English/Chinese READMEs gained
  install + quickstart sections. Limitations from 0.1.0 all still apply:
  lossy compression, LoRA-only verbatim recall 0/8, retained-prefix PPL
  pollution on unrelated text, overflow means fall back to full-context
  retrieval. Reloaded LoRA weights are INT8-dequantized, not bit-exact.

## 0.1.0 — 2026-12-27

Initial release: online LoRA state (test-time training, INT8) +
salient-token retention v2 (base-model salience, NMS, near-duplicate
suppression, density + digit-span scoring) + explicit overflow signal.
Measured on Qwen2.5-7B-Instruct 4-bit (Colab T4 16 GB): constant
2.415 MiB state, needle recall 8/8 / 7/8 / 8/8 / 7/8 at 4k/8k/16k/32k,
peak VRAM ≤ 11.66 GiB. Real-document (CPython stdlib) run saturates the
retained budget and fires the overflow signal.
