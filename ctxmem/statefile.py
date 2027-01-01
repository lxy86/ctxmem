"""Pure-stdlib parsing of ctxmem state files (no torch needed).

Kept separate from core.py so ``ctxmem inspect`` / ``--version`` work
in an environment without torch installed.
"""
from __future__ import annotations

import io
import struct


def inspect_state(data: bytes) -> dict:
    """Parse a serialized state header without loading a model.

    Returns layout metadata (LoRA matrix count/shapes, retained-token
    count vs budget, overflow counters, total size). Raises ValueError
    on truncated or non-ctxmem input. Used by ``ctxmem inspect``.
    """
    buf = io.BytesIO(data)
    if buf.read(5) != b"CTXM1":
        raise ValueError("not a ctxmem state file (bad magic, expected CTXM1)")
    raw = buf.read(4)
    if len(raw) < 4:
        raise ValueError("truncated ctxmem state (missing LoRA count)")
    n_lora = struct.unpack("<I", raw)[0]
    shapes = []
    for _ in range(n_lora * 2):
        raw = buf.read(12)
        if len(raw) < 12:
            raise ValueError("truncated ctxmem state (LoRA header)")
        r, c, _scale = struct.unpack("<IIf", raw)
        shapes.append([r, c])
        if len(buf.read(r * c)) < r * c:
            raise ValueError("truncated ctxmem state (LoRA payload)")
    raw = buf.read(8)
    if len(raw) < 8:
        raise ValueError("truncated ctxmem state (retained header)")
    retained, budget = struct.unpack("<II", raw)
    if len(buf.read(4 * budget)) < 4 * budget:
        raise ValueError("truncated ctxmem state (retained payload)")
    raw = buf.read(8)
    if len(raw) < 8:
        raise ValueError("truncated ctxmem state (overflow counters)")
    salient_total, salient_evicted = struct.unpack("<II", raw)
    return {
        "format": "CTXM1",
        "state_bytes": len(data),
        "state_mib": round(len(data) / 1048576, 3),
        "lora_matrices": n_lora,
        "lora_shapes": shapes,
        "retained_tokens": retained,
        "retained_budget": budget,
        "salient_total": salient_total,
        "salient_evicted": salient_evicted,
        "evict_ratio": round(salient_evicted / max(1, salient_total), 4),
    }
