from __future__ import annotations

import copy
import gc
import io
import math
import os
import struct
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path

from .statefile import inspect_state  # noqa: F401  (re-exported)

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class CtxMemConfig:
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_targets: tuple = ("q_proj", "v_proj")
    chunk_tokens: int = 512
    ttt_lr: float = 1e-3
    max_delta_norm: float = 0.15      # per-matrix Frobenius clamp on B@A
    retained_budget: int = 2048       # max verbatim tokens kept
    span_radius: int = 16             # tokens kept around a salient token
    retain_base_model: bool = True   # score salience with LoRA disabled
    salience_quantile: float = 0.95   # per-chunk surprisal threshold
    overflow_evict_ratio: float = 0.5  # evicted salient mass ratio -> overflow
    # retention v2 (2026-12-26): each toggle ablatable, defaults on
    nms: bool = True                  # non-max suppression of salient picks
    near_dup_threshold: float = 0.5   # shingle containment above -> skip span
    density_score: bool = True        # score = excess surprisal / sqrt(len)
    rare_boost: float = 2.0           # score multiplier for digit-bearing spans
    separator: bool = True            # newline token between retained spans
    max_spans_per_chunk: int = 16


@dataclass
class OverflowSignal:
    overflowed: bool = False
    salient_total: int = 0
    salient_evicted: int = 0

    @property
    def evict_ratio(self) -> float:
        return self.salient_evicted / max(1, self.salient_total)


class LoRALinear(nn.Module):
    """Frozen linear + trainable low-rank delta (B@A), zero-init B."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scaling = alpha / rank
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(
            torch.randn(rank, base.in_features, device=dev, dtype=torch.float32) * 0.01
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base.out_features, rank, device=dev, dtype=torch.float32)
        )
        self.enabled = True

    def forward(self, x):
        out = self.base(x)
        if self.enabled:
            delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B)
            out = out + (delta * self.scaling).to(out.dtype)
        return out

    def delta_norm(self) -> float:
        with torch.no_grad():
            return float((self.lora_B @ self.lora_A).norm())


def _quantize_int8(t: torch.Tensor):
    scale = float(t.abs().max()) / 127.0 if t.numel() and float(t.abs().max()) > 0 else 1.0
    q = torch.clamp(torch.round(t / scale), -127, 127).to(torch.int8)
    return q, scale



class CtxMem:
    def __init__(self, model, tokenizer, config: CtxMemConfig | None = None):
        self.cfg = config or CtxMemConfig()
        self.model = model
        self.tok = tokenizer
        self.device = next(model.parameters()).device
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.loras: dict[str, LoRALinear] = {}
        self._inject_lora()
        self.retained_ids: list[int] = []
        self._spans: list[tuple[list[int], float]] = []  # (token ids, score)
        self._span_hashes: set[int] = set()
        self.overflow = OverflowSignal()
        self.tokens_ingested = 0
        self.stats = {"ingest_s": 0.0, "chunks": 0}
        self._prefix_cache = {}

    # ---------- setup ----------
    def _inject_lora(self):
        cfg = self.cfg
        for name, module in list(self.model.named_modules()):
            if isinstance(module, LoRALinear):
                # model already wrapped by a previous CtxMem: reset and reuse
                with torch.no_grad():
                    module.lora_A.normal_(std=0.01)
                    module.lora_B.zero_()
                module.enabled = True
                module.lora_A.requires_grad_(True)
                module.lora_B.requires_grad_(True)
                self.loras[name] = module
                continue
            if not isinstance(module, nn.Linear):
                continue
            if name.rsplit(".", 1)[-1] not in cfg.lora_targets:
                continue
            parent_name, _, attr = name.rpartition(".")
            parent = self.model.get_submodule(parent_name) if parent_name else self.model
            lora = LoRALinear(module, cfg.lora_rank, cfg.lora_alpha)
            setattr(parent, attr, lora)
            self.loras[name] = lora

    def _lora_params(self):
        ps = []
        for l in self.loras.values():
            ps += [l.lora_A, l.lora_B]
        return ps

    def set_lora_enabled(self, on: bool):
        for l in self.loras.values():
            l.enabled = on

    # ---------- ingest ----------
    @torch.no_grad()
    def _surprisal(self, ids: torch.Tensor) -> torch.Tensor:
        out = self.model(input_ids=ids.unsqueeze(0))
        logp = F.log_softmax(out.logits[0, :-1].float(), dim=-1)
        tgt = ids[1:]
        nll = -logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        return torch.cat([torch.zeros(1, device=ids.device), nll])

    def ingest_ids(self, ids: list[int], train: bool = True) -> dict:
        """Ingest a token stream chunk by chunk. Returns per-call stats."""
        cfg = self.cfg
        t0 = time.perf_counter()
        opt = torch.optim.SGD(self._lora_params(), lr=cfg.ttt_lr) if train else None
        losses = []
        for s in range(0, len(ids), cfg.chunk_tokens):
            chunk = ids[s : s + cfg.chunk_tokens]
            if len(chunk) < 8:
                continue
            x = torch.tensor(chunk, dtype=torch.long, device=self.device)
            if train:
                if cfg.retain_base_model:
                    # salience from the frozen base model: an evolving LoRA
                    # shifts surprisal and degrades retention selection
                    # (measured: retained-only recall 4/8 with TTT-scored
                    # retention vs 7/8 base-scored at 8k, 0.5B CPU)
                    self.set_lora_enabled(False)
                    self._retain(chunk, self._surprisal(x))
                    self.set_lora_enabled(True)
                self.model.train()
                out = self.model(input_ids=x.unsqueeze(0), labels=x.unsqueeze(0))
                if not cfg.retain_base_model:
                    with torch.no_grad():
                        logp = F.log_softmax(out.logits[0, :-1].float(), dim=-1)
                        nll = -logp.gather(1, x[1:].unsqueeze(1)).squeeze(1)
                        surp = torch.cat([torch.zeros(1, device=x.device), nll])
                    self._retain(chunk, surp)
                opt.zero_grad()
                out.loss.backward()
                torch.nn.utils.clip_grad_norm_(self._lora_params(), 1.0)
                opt.step()
                self._clamp_deltas()
                losses.append(float(out.loss.detach()))
            else:
                self._retain(chunk, self._surprisal(x))
            self.tokens_ingested += len(chunk)
            self.stats["chunks"] += 1
        self.model.eval()
        self._prefix_cache.clear()
        dt = time.perf_counter() - t0
        self.stats["ingest_s"] += dt
        return {"seconds": dt, "mean_loss": sum(losses) / len(losses) if losses else None,
                "overflow": self.overflow.overflowed}

    def ingest_text(self, text: str, train: bool = True) -> dict:
        return self.ingest_ids(self.tok(text, add_special_tokens=False)["input_ids"], train)

    def _clamp_deltas(self):
        with torch.no_grad():
            for l in self.loras.values():
                n = l.delta_norm()
                if n > self.cfg.max_delta_norm and n > 0:
                    l.lora_B.mul_(self.cfg.max_delta_norm / n)

    def _shingles(self, ids: list[int]) -> set:
        return {tuple(ids[i:i + 4]) for i in range(max(0, len(ids) - 3))}

    def _is_near_dup(self, ids: list[int]) -> bool:
        if self.cfg.near_dup_threshold >= 1.0:
            return False
        sh = self._shingles(ids)
        if not sh:
            return False
        for other, _ in self._spans:
            osh = self._shingles(other)
            if osh and len(sh & osh) / min(len(sh), len(osh)) > self.cfg.near_dup_threshold:
                return True
        return False

    def _has_digit(self, ids: list[int]) -> bool:
        if not hasattr(self, "_digit_cache"):
            self._digit_cache = {}
        for t in ids:
            if t not in self._digit_cache:
                try:
                    txt = self.tok.convert_ids_to_tokens([t])[0]
                except Exception:
                    txt = self.tok.decode([t])
                self._digit_cache[t] = any(c.isdigit() for c in txt)
            if self._digit_cache[t]:
                return True
        return False

    def _retain(self, chunk: list[int], surp: torch.Tensor):
        """Span-level retention.

        v1 merged every salient position into spans, producing 40-165
        token spans of repeated filler that ate the budget and evicted
        needle facts (16k: only 5/8 needles retained). v2: NMS picks
        (bounded span count/length), near-duplicate suppression via
        token-shingle containment, density scoring, and a score boost
        for digit-bearing spans (codes/identifiers). Each piece is a
        config toggle so the benchmark can ablate it.
        """
        cfg = self.cfg
        if not chunk:
            return
        thr = float(torch.quantile(surp.float(), cfg.salience_quantile))
        salient = [i for i in range(len(chunk))
                   if float(surp[i]) >= thr and float(surp[i]) > 1.0]
        if cfg.nms:
            picks = []
            for i in sorted(salient, key=lambda i: -float(surp[i])):
                if all(abs(i - p) > cfg.span_radius for p in picks):
                    picks.append(i)
                if len(picks) >= cfg.max_spans_per_chunk:
                    break
            spans = [(max(0, i - cfg.span_radius),
                      min(len(chunk), i + cfg.span_radius + 1))
                     for i in sorted(picks)]
        else:
            spans = []
            for i in salient:
                lo, hi = max(0, i - cfg.span_radius), min(len(chunk), i + cfg.span_radius + 1)
                if spans and lo <= spans[-1][1]:
                    spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
                else:
                    spans.append((lo, hi))
        for lo, hi in spans:
            ids = chunk[lo:hi]
            h = hash(tuple(ids))
            if h in self._span_hashes or self._is_near_dup(ids):
                continue
            self._span_hashes.add(h)
            if cfg.density_score:
                excess = sum(max(0.0, float(surp[j]) - thr) for j in range(lo, hi))
                score = excess / math.sqrt(len(ids))
            else:
                score = max(float(surp[j]) for j in range(lo, hi))
            if cfg.rare_boost != 1.0 and self._has_digit(ids):
                score *= cfg.rare_boost
            self._spans.append((ids, score))
            self.overflow.salient_total += len(ids)
        # evict lowest-score spans until within budget (separators count)
        def total_tokens():
            n = sum(len(ids) for ids, _ in self._spans)
            return n + max(0, len(self._spans) - 1) if cfg.separator else n
        while total_tokens() > cfg.retained_budget and self._spans:
            idx = min(range(len(self._spans)), key=lambda i: self._spans[i][1])
            ids, _ = self._spans.pop(idx)
            self._span_hashes.discard(hash(tuple(ids)))
            self.overflow.salient_evicted += len(ids)
        if cfg.separator and self._spans:
            if not hasattr(self, "_sep_id"):
                try:
                    self._sep_id = self.tok("\n", add_special_tokens=False)["input_ids"][-1]
                except Exception:
                    self._sep_id = 198
            self.retained_ids = []
            for k, (ids, _) in enumerate(self._spans):
                if k:
                    self.retained_ids.append(self._sep_id)
                self.retained_ids += ids
        else:
            self.retained_ids = [t for ids, _ in self._spans for t in ids]
        if self.overflow.evict_ratio > cfg.overflow_evict_ratio:
            self.overflow.overflowed = True

    # ---------- state size / serialization ----------
    def state_bytes(self) -> int:
        return len(self.serialize())

    def serialize(self) -> bytes:
        buf = io.BytesIO()
        buf.write(b"CTXM1")
        buf.write(struct.pack("<I", len(self.loras)))
        for name in sorted(self.loras):
            l = self.loras[name]
            for t in (l.lora_A.detach().cpu(), l.lora_B.detach().cpu()):
                q, scale = _quantize_int8(t)
                buf.write(struct.pack("<IIf", q.shape[0], q.shape[1], scale))
                buf.write(q.numpy().tobytes())
        # fixed-size slot: retained tokens padded to the full budget so the
        # serialized state size is constant regardless of fill level
        retained = self.retained_ids[: self.cfg.retained_budget]
        padded = retained + [0] * (self.cfg.retained_budget - len(retained))
        buf.write(struct.pack("<II", len(retained), self.cfg.retained_budget))
        buf.write(struct.pack(f"<{len(padded)}i", *padded))
        buf.write(struct.pack("<II", self.overflow.salient_total, self.overflow.salient_evicted))
        return buf.getvalue()

    def load_state(self, data: bytes):
        """Restore a state produced by :meth:`serialize`.

        Note the LoRA weights come back INT8-dequantized, i.e. close to
        but not bit-identical with the pre-save weights. Raises
        ValueError on bad magic, truncation, or a LoRA layout that does
        not match this model/config (instead of a bare assert, which
        ``python -O`` would strip).
        """
        # validate structure first so a corrupt file cannot half-load
        info = inspect_state(data)
        names = sorted(self.loras)
        if info["lora_matrices"] != len(names):
            raise ValueError(
                f"LoRA layout mismatch: state has {info['lora_matrices']} "
                f"matrices, this model/config has {len(names)}")
        expected = []
        for name in names:
            l = self.loras[name]
            expected += [list(l.lora_A.shape), list(l.lora_B.shape)]
        if info["lora_shapes"] != expected:
            raise ValueError(
                f"LoRA shape mismatch: state {info['lora_shapes']} "
                f"vs this model/config {expected}")
        buf = io.BytesIO(data)
        buf.read(5)
        struct.unpack("<I", buf.read(4))
        for name in names:
            l = self.loras[name]
            for attr in ("lora_A", "lora_B"):
                r, c, scale = struct.unpack("<IIf", buf.read(12))
                q = torch.frombuffer(bytearray(buf.read(r * c)), dtype=torch.int8).reshape(r, c)
                with torch.no_grad():
                    getattr(l, attr).copy_((q.float() * scale).to(self.device))
        m, budget = struct.unpack("<II", buf.read(8))
        self.retained_ids = list(struct.unpack(f"<{budget}i", buf.read(4 * budget)))[:m]
        self._spans = [(self.retained_ids, 0.0)] if m else []
        self._span_hashes = set()
        st, se = struct.unpack("<II", buf.read(8))
        self.overflow = OverflowSignal(
            overflowed=(se / max(1, st)) > self.cfg.overflow_evict_ratio,
            salient_total=st, salient_evicted=se)
        self._prefix_cache.clear()  # retained prefix changed; drop stale KV

    # ---------- file persistence / lifecycle (v0.2.0) ----------
    def save(self, path: str | Path) -> int:
        """Write the fixed-size state to ``path`` atomically.

        Returns the number of bytes written (== :meth:`state_bytes`).
        The write goes to a temp file in the same directory and is
        renamed over the target, so a crash mid-save cannot leave a
        truncated state behind.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = self.serialize()
        fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=path.name + ".", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise
        return len(data)

    def load(self, path: str | Path) -> "CtxMem":
        """Load a state file written by :meth:`save`. Returns self."""
        self.load_state(Path(path).read_bytes())
        return self

    @classmethod
    def from_state(cls, model, tokenizer, path: str | Path,
                   config: CtxMemConfig | None = None) -> "CtxMem":
        """Build a CtxMem around ``model`` and restore a saved state."""
        return cls(model, tokenizer, config).load(path)

    def state_info(self) -> dict:
        """Human/log-friendly snapshot of the current memory state."""
        n = self.state_bytes()
        return {
            "state_bytes": n,
            "state_mib": round(n / 1048576, 3),
            "retained_tokens": len(self.retained_ids),
            "retained_budget": self.cfg.retained_budget,
            "tokens_ingested": self.tokens_ingested,
            "lora_matrices": len(self.loras),
            "overflowed": self.overflow.overflowed,
            "evict_ratio": round(self.overflow.evict_ratio, 4),
            "salient_total": self.overflow.salient_total,
            "salient_evicted": self.overflow.salient_evicted,
        }

    def reset(self) -> None:
        """Forget everything: zero the LoRA delta, drop retained tokens
        and overflow counters, clear the cached prefix KV. The base
        model and config are untouched, so the instance can ingest a
        fresh context immediately."""
        with torch.no_grad():
            for l in self.loras.values():
                l.lora_A.normal_(std=0.01)
                l.lora_B.zero_()
        self.set_lora_enabled(True)
        self.retained_ids = []
        self._spans = []
        self._span_hashes = set()
        self.overflow = OverflowSignal()
        self.tokens_ingested = 0
        self.stats = {"ingest_s": 0.0, "chunks": 0}
        self._prefix_cache.clear()

    def close(self) -> None:
        """Free the cached retained-prefix KV. Idempotent.

        Does not detach the LoRA modules from the model or erase the
        memory; call :meth:`reset` for that.
        """
        self._prefix_cache.clear()
        gc.collect()

    def __enter__(self) -> "CtxMem":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.close()
        return False

    # ---------- query ----------
    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 24,
                 use_retained: bool = True, use_lora: bool = True) -> str:
        """Greedy generation; retained-prefix KV is cached across queries."""
        self.set_lora_enabled(use_lora)
        self.model.eval()
        prefix = self.retained_ids if use_retained else []
        pids = self.tok(prompt, add_special_tokens=False)["input_ids"]
        past = None
        if prefix:
            key = (hash(tuple(prefix)), use_lora)
            if key not in self._prefix_cache:
                self._prefix_cache.clear()
                ids = torch.tensor([prefix], dtype=torch.long, device=self.device)
                # chunked prefill bounds peak memory on long prefixes
                for i in range(0, len(prefix), 1024):
                    out = self.model(input_ids=ids[:, i:i+1024],
                                     past_key_values=past, use_cache=True)
                    past = out.past_key_values
                self._prefix_cache[key] = past
            past = copy.deepcopy(self._prefix_cache[key])
        ids = torch.tensor([pids], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids, past_key_values=past, use_cache=True)
        past = out.past_key_values
        gen = [int(out.logits[0, -1].argmax())]
        for _ in range(max_new_tokens - 1):
            out = self.model(input_ids=torch.tensor([[gen[-1]]], device=self.device),
                             past_key_values=past, use_cache=True)
            past = out.past_key_values
            gen.append(int(out.logits[0, -1].argmax()))
        self.set_lora_enabled(True)
        del past, out
        gc.collect()
        return self.tok.decode(gen, skip_special_tokens=True)

    @torch.no_grad()
    def perplexity(self, text: str, use_retained: bool = True, use_lora: bool = True) -> float:
        self.set_lora_enabled(use_lora)
        self.model.eval()
        prefix = self.retained_ids if use_retained else []
        tids = self.tok(text, add_special_tokens=False)["input_ids"]
        ids = torch.tensor([prefix + tids], dtype=torch.long, device=self.device)
        labels = ids.clone()
        labels[0, : len(prefix)] = -100
        loss = float(self.model(input_ids=ids, labels=labels).loss)
        self.set_lora_enabled(True)
        return math.exp(loss)
