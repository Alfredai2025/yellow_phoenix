#!/usr/bin/env python3
"""living_cheatsheet.py — Enterprise frequency-adaptive + human-memory-consolidation cache.

Approved 2026-12-18 (user: "wire them into LLM's read/write loop enterprise grade").

Mechanisms stolen & combined (see ~/yp_ann/cheatsheet_20261218/REPORT.md):
  1. S3-FIFO (Yang et al., SOSP 2023): Small probation FIFO + Main FIFO + Ghost hash queue.
     2-bit saturating frequency on hit (O(1), NO list relink). One-hit wonders demote fast;
     reused items promote to Main; ghost hits re-enter Main directly.
  2. MemoryBank Ebbinghaus retention (2024): per-item memory strength S (hours); on recall
     S grows (+0.5h, capped 64h); retention R = exp(-elapsed_hours / S) — parenthesized
     correctly (avoids MemoryBank's exp(-t/5*S) precedence bug).
  3. Generative Agents (2023): importance (1..10) x retention x verified strength ranking.
  4. Letta Sleep-Time Compute (2025): daytime reads/writes leave bounded traces; idle
     consolidation (scripts/cheatsheet_consolidate.py) decays, dedups, compacts & exports
     a warm static n-gram corpus.
  5. Online Speculation Cost Controller (Adaptive-SD / MagicDec): per-class EMA of measured
     draft acceptance & net speedup; disables speculation when speedup < 1.05x.

Two-Stage Verification Law (never poison the cheatsheet):
  - Schema/self-test pass -> "candidate" (warms prefix / recall ONLY; NEVER shortcut-served).
  - Campaign WIN / sealed hidden-test PASS -> "verified" (eligible for exact-SHA shortcut).
  - FAIL / NO-GAIN / Reviewer REJECT -> candidate purged, or verified memory INHIBITED.

Safety: stdlib-only, hard entry & byte caps, cross-process flock + merge-on-save + atomic
os.replace, fail-open (<5 ms budget telemetry). Never deletes raw ground-truth logs.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

BASE_DIR = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
DEFAULT_PATH = Path(os.environ.get("YP_CHEATSHEET_PATH", str(BASE_DIR / "data" / "living_cheatsheet.json")))
TRACE_LOG = Path(os.environ.get("YP_CHEATSHEET_TRACE", str(BASE_DIR / "logs" / "cheatsheet_trace.jsonl")))

SCHEMA_VERSION = 1
SMALL_RATIO = 0.15
FREQ_CAP = 3
INIT_STRENGTH_H = 4.0
MAX_STRENGTH_H = 64.0
RECALL_BOOST_H = 0.5
VERIFIED_BOOST_H = 2.0
MAX_FILE_BYTES = 8 * 1024 * 1024
TRACE_MAX_BYTES = 4 * 1024 * 1024
TRACE_RING = 512
PROMOTE_VERDICTS = frozenset({"WIN", "SEALED_PASS", "VERIFIED_PASS"})
PUNISH_VERDICTS = frozenset({"FAIL", "NO-GAIN", "REJECT", "SEALED_FAIL", "BENCH-FAILED"})


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def ebbinghaus_retention(elapsed_hours: float, strength_hours: float) -> float:
    """R = exp(-t / S). Stronger S decays slower; elapsed t=0 -> 1.0."""
    if elapsed_hours <= 0.0:
        return 1.0
    s = max(0.25, float(strength_hours))
    return math.exp(-elapsed_hours / s)


class S3FIFOCache:
    """O(1) frequency-adaptive cache (SOSP 2023 S3-FIFO) with Ebbinghaus metadata."""

    def __init__(self, capacity: int, small_ratio: float = SMALL_RATIO, clock: Callable[[], float] = time.time):
        self.capacity = max(4, int(capacity))
        self.small_cap = max(1, int(self.capacity * small_ratio))
        self.ghost_cap = max(4, int(self.capacity))
        self.clock = clock
        self.entries: Dict[str, Dict[str, Any]] = {}
        self.small_resident = 0
        self.small_q: deque = deque()
        self.main_q: deque = deque()
        self.ghost_q: deque = deque()
        self.ghost_set: Dict[str, float] = {}
        self.hits = 0
        self.misses = 0
        self.promotions = 0
        self.ghost_hits = 0
        self.evictions = 0

    def __len__(self) -> int:
        return len(self.entries)

    def peek(self, key: str) -> Optional[Dict[str, Any]]:
        return self.entries.get(key)

    def get(self, key: str) -> Optional[Dict[str, Any]]:
        e = self.entries.get(key)
        if e is None:
            self.misses += 1
            return None
        self.hits += 1
        e["freq"] = min(FREQ_CAP, int(e.get("freq", 0)) + 1)
        e["strength"] = min(MAX_STRENGTH_H, float(e.get("strength", INIT_STRENGTH_H)) + RECALL_BOOST_H)
        e["last_read"] = self.clock()
        return e

    def note_ghost_miss(self, key: str) -> bool:
        """Record an upstream lookup miss so a later put() can detect the ghost hit."""
        return key in self.ghost_set

    def put(self, key: str, value: Any, importance: int = 5, meta: Optional[dict] = None,
            tier: str = "candidate", verified_passes: int = 0) -> None:
        now = self.clock()
        existing = self.entries.get(key)
        if existing is not None:
            existing["value"] = value
            existing["meta"] = meta if meta is not None else existing.get("meta", {})
            existing["importance"] = max(1, min(10, int(importance)))
            existing["tier"] = tier
            existing["verified_passes"] = max(int(existing.get("verified_passes", 0)), int(verified_passes))
            existing["freq"] = min(FREQ_CAP, int(existing.get("freq", 0)) + 1)
            existing["last_read"] = now
            return
        was_ghost = key in self.ghost_set
        if was_ghost:
            self.ghost_hits += 1
            del self.ghost_set[key]
        entry = {
            "value": value,
            "freq": 1 if was_ghost else 0,
            "queue": "M" if was_ghost else "S",
            "importance": max(1, min(10, int(importance))),
            "strength": INIT_STRENGTH_H + (VERIFIED_BOOST_H if tier == "verified" else 0.0),
            "created": now,
            "last_read": now,
            "tier": tier,
            "verified_passes": int(verified_passes),
            "meta": meta or {},
        }
        self.entries[key] = entry
        if was_ghost:
            self.main_q.append(key)
        else:
            self.small_q.append(key)
            self.small_resident += 1
        self._evict_to_cap()

    def _drop_entry(self, key: str, to_ghost: bool = True) -> None:
        e = self.entries.pop(key, None)
        if e is not None and e.get("queue") == "S":
            self.small_resident = max(0, self.small_resident - 1)
        if e is not None and to_ghost:
            self.ghost_q.append(key)
            self.ghost_set[key] = self.clock()

    def _evict_to_cap(self) -> None:
        """True S3-FIFO per-queue bounds: Small <= small_cap, Main <= capacity - small_cap.

        Items reused in Small promote to Main (freq reset to 0); 1-hit wonders drop to Ghost.
        Main uses FIFO-reinsertion with 2-bit frequency countdown. Strictly O(1) amortized.
        """
        main_cap = max(1, self.capacity - self.small_cap)
        guard = 0
        max_steps = 8 * (self.capacity + len(self.small_q) + len(self.main_q)) + 32
        while guard < max_steps:
            guard += 1
            if self.small_resident > self.small_cap and self.small_q:
                k = self.small_q.popleft()
                e = self.entries.get(k)
                if e is None or e["queue"] != "S":
                    continue
                if int(e["freq"]) > 0:
                    self.small_resident = max(0, self.small_resident - 1)
                    e["queue"] = "M"
                    e["freq"] = 0
                    self.main_q.append(k)
                    self.promotions += 1
                else:
                    self._drop_entry(k, to_ghost=True)
                    self.evictions += 1
            elif (len(self.entries) - self.small_resident) > main_cap and self.main_q:
                k = self.main_q.popleft()
                e = self.entries.get(k)
                if e is None or e["queue"] != "M":
                    continue
                if int(e["freq"]) > 0:
                    e["freq"] = int(e["freq"]) - 1
                    self.main_q.append(k)
                else:
                    self._drop_entry(k, to_ghost=True)
                    self.evictions += 1
            else:
                break
        while len(self.ghost_q) > self.ghost_cap:
            gk = self.ghost_q.popleft()
            self.ghost_set.pop(gk, None)

    def retention(self, key: str, now: Optional[float] = None) -> float:
        e = self.entries.get(key)
        if e is None:
            return 0.0
        now = self.clock() if now is None else now
        return ebbinghaus_retention(max(0.0, (now - float(e["last_read"])) / 3600.0), float(e["strength"]))

    def rank_score(self, key: str, now: Optional[float] = None) -> float:
        e = self.entries.get(key)
        if e is None:
            return -1.0
        tier_w = {"verified": 1.0, "candidate": 0.4, "rejected": 0.0}.get(e.get("tier"), 0.4)
        return round(0.45 * (e["importance"] / 10.0) + 0.35 * self.retention(key, now) + 0.20 * tier_w, 6)

    def remove(self, key: str) -> bool:
        existed = key in self.entries
        self._drop_entry(key, to_ghost=True)
        return existed

    def stats(self) -> Dict[str, Any]:
        s_res = self.small_resident
        tot = self.hits + self.misses
        return {
            "capacity": self.capacity, "resident": len(self.entries), "small": s_res,
            "main": len(self.entries) - s_res, "ghosts": len(self.ghost_set),
            "hits": self.hits, "misses": self.misses, "hit_rate": round(self.hits / tot, 4) if tot else 0.0,
            "promotions": self.promotions, "ghost_hits": self.ghost_hits, "evictions": self.evictions,
        }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "entries": self.entries,
            "small_q": list(self.small_q),
            "main_q": list(self.main_q),
            "ghost_q": list(self.ghost_q)[-self.ghost_cap:],
            "counters": {"hits": self.hits, "misses": self.misses, "promotions": self.promotions,
                         "ghost_hits": self.ghost_hits, "evictions": self.evictions},
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any], clock: Callable[[], float] = time.time) -> "S3FIFOCache":
        c = cls(int(d.get("capacity", 1024)), clock=clock)
        raw_entries = d.get("entries") or {}
        if isinstance(raw_entries, dict) and len(raw_entries) <= c.capacity * 2:
            c.entries = {str(k): v for k, v in raw_entries.items() if isinstance(v, dict)}
        live = set(c.entries)
        c.small_q = deque(k for k in d.get("small_q", []) if k in live)
        c.main_q = deque(k for k in d.get("main_q", []) if k in live)
        c.ghost_q = deque(list(k for k in d.get("ghost_q", []) if k not in live)[-c.ghost_cap:])
        c.ghost_set = {k: clock() for k in c.ghost_q}
        for k, cnt in (d.get("counters") or {}).items():
            if hasattr(c, k):
                setattr(c, k, int(cnt))
        # Repair any missing queue membership from an interrupted/older save.
        queued = set(c.small_q) | set(c.main_q)
        c.small_resident = sum(1 for e in c.entries.values() if e.get("queue") == "S")
        for k, e in c.entries.items():
            if k not in queued:
                (c.main_q if e.get("queue") == "M" else c.small_q).append(k)
        c._evict_to_cap()
        return c


class LivingCheatsheet:
    """Unified read/write cheatsheet across L0 answers, L1 spans, L3 prefix heat + spec EMA."""

    def __init__(self, path: Optional[Path] = None, trace_path: Optional[Path] = None,
                 budget_ms: float = 5.0, clock: Callable[[], float] = time.time):
        # Resolve env overrides at construction time (not import time) so late-bound configs work.
        base = Path(os.environ.get("YP_BASE_DIR", str(BASE_DIR)))
        self.path = Path(path) if path is not None else Path(os.environ.get("YP_CHEATSHEET_PATH", str(base / "data" / "living_cheatsheet.json")))
        self.trace_path = Path(trace_path) if trace_path is not None else Path(os.environ.get("YP_CHEATSHEET_TRACE", str(base / "logs" / "cheatsheet_trace.jsonl")))
        self.budget_ms = float(budget_ms)
        self.clock = clock
        self.enabled = os.environ.get("YP_CHEATSHEET", "1") == "1"
        self.answers = S3FIFOCache(int(os.environ.get("YP_CS_ANSWERS_CAP", "2048")), clock=clock)
        self.spans = S3FIFOCache(int(os.environ.get("YP_CS_SPANS_CAP", "1024")), clock=clock)
        self.prefixes = S3FIFOCache(int(os.environ.get("YP_CS_PREFIX_CAP", "1024")), clock=clock)
        self.spec_ema: Dict[str, Dict[str, float]] = {}
        self.tombstones: Dict[str, float] = {}  # key -> inhibited_ts (poisoned memories stay inhibited)
        self.trace_ring: deque = deque(maxlen=TRACE_RING)
        self.budget_overruns = 0
        self.errors = 0
        self._dirty_writes = 0
        self._last_save = self.clock()
        self._disk_sig = None
        self._load()

    # ---------- READ ----------
    def lookup(self, prompt_class: str, prompt: str,
               verify_fn: Optional[Callable[[str], bool]] = None) -> Optional[str]:
        """Exact full-SHA256 verified shortcut. Candidates are NEVER shortcut-served."""
        if not self.enabled:
            return None
        t0 = time.monotonic()
        try:
            p_sha = sha256_text(prompt)
            self._touch_prefix(prompt_class, prompt)
            key = f"{prompt_class}:{p_sha}"
            hit = self.answers.get(key)
            if hit is None or hit.get("tier") != "verified":
                return None
            val = hit.get("value")
            if not isinstance(val, dict):
                return None
            resp = val.get("response")
            if not isinstance(resp, str) or not resp:
                return None
            if verify_fn is not None and not verify_fn(resp):
                self.inhibit(prompt_class, prompt, reason="shortcut_verify_failed")
                return None
            return resp
        except Exception:
            self.errors += 1
            return None
        finally:
            if (time.monotonic() - t0) * 1000.0 > self.budget_ms:
                self.budget_overruns += 1

    def recall_spans(self, prompt_class: str, error_signature: str, k: int = 2) -> list:
        """Return up to k verified error->fix lessons for prompt injection (read path)."""
        if not self.enabled or not error_signature:
            return []
        try:
            sig = sha256_text(error_signature.strip()[:400])
            e = self.spans.get(f"{prompt_class}:{sig}")
            if not e or e.get("tier") != "verified":
                return []
            v = e.get("value") or {}
            return [v] if isinstance(v, dict) else []
        except Exception:
            self.errors += 1
            return []

    # ---------- WRITE ----------
    def record_candidate(self, prompt_class: str, prompt: str, response: str,
                         source: str = "schema", importance: int = 4) -> None:
        if not self.enabled or not response:
            return
        try:
            p_sha = sha256_text(prompt)
            key = f"{prompt_class}:{p_sha}"
            prev = self.answers.peek(key)
            if prev and prev.get("tier") == "verified":
                # Never downgrade an already benchmark-verified winner back to candidate.
                return
            self.answers.put(key, {"response": response, "prompt_class": prompt_class,
                                   "prompt_sha256": p_sha, "source": source},
                             importance=importance, tier="candidate",
                             meta={"source": source})
            # Write cheatsheet coalescing: batch candidate flushes (16 writes or 5s), never fsync per token.
            self._dirty_writes += 1
            if self._dirty_writes >= 16 or (self.clock() - self._last_save) >= 5.0:
                self._save()
        except Exception:
            self.errors += 1

    def record_verdict(self, prompt_class: str, prompt: str, response: str,
                       verdict: str, reason: str = "", error_sig: str = "") -> None:
        """Campaign / sealed-test write-back: promote winners, inhibit/purge losers."""
        if not self.enabled:
            return
        try:
            p_sha = sha256_text(prompt)
            key = f"{prompt_class}:{p_sha}"
            v = str(verdict or "").upper()
            durable = False
            if v in PROMOTE_VERDICTS and response:
                prev = self.answers.peek(key)
                passes = int(prev.get("verified_passes", 0)) + 1 if prev else 1
                imp = min(10, int(prev.get("importance", 5)) + 2) if prev else 7
                durable = True
                self.tombstones.pop(key, None)
                self.answers.put(key, {"response": response, "prompt_class": prompt_class,
                                       "prompt_sha256": p_sha, "source": "verified_verdict"},
                                 importance=imp, tier="verified", verified_passes=passes,
                                 meta={"verdict": v, "reason": reason[:200]})
                e = self.answers.entries[key]
                e["strength"] = min(MAX_STRENGTH_H, float(e["strength"]) + VERIFIED_BOOST_H)
                e["freq"] = FREQ_CAP
                if e["queue"] == "S":
                    self.answers.small_resident = max(0, self.answers.small_resident - 1)
                    e["queue"] = "M"
                    self.answers.main_q.append(key)
                if error_sig:
                    self._record_fix_span(prompt_class, error_sig, response, v)
            elif v in PUNISH_VERDICTS:
                durable = True
                self.inhibit(prompt_class, prompt, reason=f"{v}:{reason[:120]}", save=False)
                if error_sig and response:
                    self._record_fix_span(prompt_class, error_sig, response, v)
            self._save(durable=durable)
        except Exception:
            self.errors += 1

    def inhibit(self, prompt_class: str, prompt: str, reason: str = "", save: bool = True) -> None:
        """Targeted GABA-style inhibition: remove a poisoned/failed memory for this exact prompt."""
        try:
            key = f"{prompt_class}:{sha256_text(prompt)}"
            self.tombstones[key] = self.clock()
            if len(self.tombstones) > 4096:
                for tk in sorted(self.tombstones, key=self.tombstones.get)[:1024]:
                    self.tombstones.pop(tk, None)
            self.answers.remove(key)
            if save:
                self._save(durable=True)
        except Exception:
            self.errors += 1

    def record_speculation(self, prompt_class: str, draft_n: int, accepted_n: int,
                           baseline_tps: float, measured_tps: float) -> None:
        """Online speculation controller input: EMA of acceptance & net speedup."""
        if not self.enabled or draft_n <= 0:
            return
        try:
            st = self.spec_ema.setdefault(prompt_class, {"n": 0.0, "acc": 0.0, "speedup": 1.0})
            alpha = 0.25
            acc = max(0.0, min(1.0, accepted_n / max(1, draft_n)))
            spd = max(0.1, measured_tps / baseline_tps) if baseline_tps > 0 else 1.0
            st["n"] += 1.0
            st["acc"] = acc if st["n"] == 1 else (1 - alpha) * st["acc"] + alpha * acc
            st["speedup"] = spd if st["n"] == 1 else (1 - alpha) * st["speedup"] + alpha * spd
        except Exception:
            self.errors += 1

    def should_speculate(self, prompt_class: str, min_speedup: float = 1.05, min_samples: int = 8) -> bool:
        st = self.spec_ema.get(prompt_class)
        if not st or st["n"] < min_samples:
            return True  # optimistic until enough measured evidence accumulates
        return st["speedup"] >= min_speedup

    def trace(self, event: Dict[str, Any]) -> None:
        """Bounded hippocampal read/write trace (in-memory ring + 4 MB rotating JSONL)."""
        try:
            rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(self.clock())), **event}
            self.trace_ring.append(rec)
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            if self.trace_path.exists() and self.trace_path.stat().st_size > TRACE_MAX_BYTES:
                self.trace_path.replace(self.trace_path.with_suffix(".jsonl.1"))
            with self.trace_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, separators=(",", ":")) + "\n")
        except Exception:
            self.errors += 1

    def _record_fix_span(self, prompt_class: str, error_sig: str, response: str, verdict: str) -> None:
        sig = sha256_text(error_sig.strip()[:400])
        snippet = response[:1500] if verdict in PROMOTE_VERDICTS else ""
        self.spans.put(f"{prompt_class}:{sig}",
                       {"error_sig": error_sig[:300], "snippet": snippet, "verdict": verdict},
                       importance=7 if snippet else 3, tier="verified" if snippet else "rejected",
                       meta={"error_sig": error_sig[:200]})

    def _touch_prefix(self, prompt_class: str, prompt: str) -> None:
        # Static prefix = leading 512 chars (system/constitution/rules block before card JSON).
        prefix = prompt[:512]
        if len(prefix) < 128:
            return
        ph = sha256_text(prefix)
        key = f"{prompt_class}:{ph}"
        e = self.prefixes.peek(key)
        if e is None:
            self.prefixes.put(key, {"chars": len(prefix), "sample": prefix[:160]}, importance=3)
        else:
            self.prefixes.get(key)
            v = e["value"]
            v["chars"] = max(int(v.get("chars", 0)), len(prefix))

    # ---------- PERSISTENCE (flock + merge-on-save + atomic replace) ----------
    def _load(self) -> None:
        if not self.path.exists():
            return
        try:
            with self.path.open("r", encoding="utf-8") as f:
                fcntl.flock(f.fileno(), fcntl.LOCK_SH)
                try:
                    d = json.loads(f.read() or "{}")
                finally:
                    fcntl.flock(f.fileno(), fcntl.LOCK_UN)
            if int(d.get("version", 0)) != SCHEMA_VERSION:
                return
            self.answers = S3FIFOCache.from_dict(d.get("answers") or {}, clock=self.clock)
            self.spans = S3FIFOCache.from_dict(d.get("spans") or {}, clock=self.clock)
            self.prefixes = S3FIFOCache.from_dict(d.get("prefixes") or {}, clock=self.clock)
            self.spec_ema = {k: dict(v) for k, v in (d.get("spec_ema") or {}).items() if isinstance(v, dict)}
            self.tombstones = {str(k): float(v) for k, v in (d.get("tombstones") or {}).items()}
            st = self.path.stat()
            self._disk_sig = (st.st_mtime_ns, st.st_size)
        except Exception:
            self.errors += 1

    def _merge_from_disk_locked(self) -> None:
        """Under exclusive flock: merge newer verified_passes/last_read so 5 daemons never clobber."""
        if not self.path.exists():
            return
        try:
            st = self.path.stat()
            if self._disk_sig is not None and (st.st_mtime_ns, st.st_size) == self._disk_sig:
                return  # single-writer fast path: disk unchanged since our own load/save
            d = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            if int(d.get("version", 0)) != SCHEMA_VERSION:
                return
            for tk, tv in (d.get("tombstones") or {}).items():
                self.tombstones[str(tk)] = max(float(tv), float(self.tombstones.get(str(tk), 0.0)))
            for name in ("answers", "spans", "prefixes"):
                mine: S3FIFOCache = getattr(self, name)
                theirs = (d.get(name) or {}).get("entries") or {}
                for k, te in theirs.items():
                    tomb_ts = self.tombstones.get(k)
                    if tomb_ts is not None and float(te.get("created", 0)) <= tomb_ts:
                        mine.remove(k)
                        continue
                    me = mine.entries.get(k)
                    if me is None:
                        if te.get("tier") != "rejected":
                            mine.entries[k] = te
                            if te.get("queue") == "M":
                                mine.main_q.append(k)
                            else:
                                mine.small_q.append(k)
                                mine.small_resident += 1
                    else:
                        if int(te.get("verified_passes", 0)) > int(me.get("verified_passes", 0)):
                            me["verified_passes"] = int(te["verified_passes"])
                            if te.get("tier") == "verified":
                                me["tier"] = "verified"
                                me["value"] = te.get("value", me["value"])
                        if float(te.get("last_read", 0)) > float(me.get("last_read", 0)):
                            me["last_read"] = float(te["last_read"])
                        me["freq"] = max(int(me.get("freq", 0)), int(te.get("freq", 0)))
                mine._evict_to_cap()
            for k, tv in (d.get("spec_ema") or {}).items():
                mv = self.spec_ema.get(k)
                if mv is None or float(tv.get("n", 0)) > float(mv.get("n", 0)):
                    self.spec_ema[k] = dict(tv)
        except Exception:
            self.errors += 1

    def flush(self) -> None:
        if self._dirty_writes > 0:
            self._save(durable=False)

    def _save(self, durable: bool = False) -> None:
        """Atomic persist under flock. Candidate batches skip fsync (recomputable); verified verdicts fsync."""
        self._dirty_writes = 0
        self._last_save = self.clock()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        lock_path = self.path.with_suffix(".lock")
        with lock_path.open("w") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            try:
                self._merge_from_disk_locked()
                payload = {
                    "version": SCHEMA_VERSION,
                    "saved_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "answers": self.answers.to_dict(),
                    "spans": self.spans.to_dict(),
                    "prefixes": self.prefixes.to_dict(),
                    "spec_ema": self.spec_ema,
                    "tombstones": self.tombstones,
                }
                blob = json.dumps(payload, separators=(",", ":"))
                if len(blob) > MAX_FILE_BYTES and len(blob.encode("utf-8")) > MAX_FILE_BYTES:
                    # Drop lowest-ranked unverified candidates until under hard byte cap.
                    cands = [(self.answers.rank_score(k), k) for k, e in self.answers.entries.items()
                             if e.get("tier") != "verified"]
                    for _, k in sorted(cands)[: max(1, len(cands) // 4)]:
                        self.answers.remove(k)
                    payload["answers"] = self.answers.to_dict()
                    blob = json.dumps(payload, separators=(",", ":"))
                tmp = self.path.with_name(f"{self.path.name}.{os.getpid()}.tmp")
                with tmp.open("w", encoding="utf-8") as tf:
                    tf.write(blob)
                    tf.flush()
                    if durable:
                        os.fsync(tf.fileno())
                os.replace(tmp, self.path)
                st = self.path.stat()
                self._disk_sig = (st.st_mtime_ns, st.st_size)
            finally:
                fcntl.flock(lf.fileno(), fcntl.LOCK_UN)

    def stats(self) -> Dict[str, Any]:
        return {
            "enabled": self.enabled, "path": str(self.path),
            "answers": self.answers.stats(), "spans": self.spans.stats(), "prefixes": self.prefixes.stats(),
            "verified_answers": sum(1 for e in self.answers.entries.values() if e.get("tier") == "verified"),
            "candidate_answers": sum(1 for e in self.answers.entries.values() if e.get("tier") == "candidate"),
            "spec_ema": self.spec_ema, "budget_overruns": self.budget_overruns, "errors": self.errors,
        }


_DEFAULT_INSTANCE: Optional[LivingCheatsheet] = None


def get_cheatsheet() -> LivingCheatsheet:
    global _DEFAULT_INSTANCE
    if _DEFAULT_INSTANCE is None:
        import atexit
        _DEFAULT_INSTANCE = LivingCheatsheet()
        atexit.register(_DEFAULT_INSTANCE.flush)
    return _DEFAULT_INSTANCE


def reset_cheatsheet_for_tests() -> None:
    global _DEFAULT_INSTANCE
    _DEFAULT_INSTANCE = None
