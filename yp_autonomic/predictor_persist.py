"""Predictor/causal web persistence — the brain's daily amnesia, cured.

Copies the Reading Room's proven pattern: atomic tmp+rename, audited
exports, load-merge semantics matching each structure's own update
pattern (causal hits/misses are additive counters; preempt history
appends), idempotent re-feeds via fed-keys. Export honors breaker/STOP;
export failure audits ERROR and never crashes the agent loop.
"""
import os
import json
import hashlib
import datetime
from pathlib import Path

BASE = Path("/Users/mac/yellow_phoenix")
STATE_DIR = BASE / "data" / "autonomic"
STATE_FILE = STATE_DIR / "predictor_state.json"
FED_FILE = STATE_DIR / "predictor_fed.json"
STATE_DIR.mkdir(parents=True, exist_ok=True)

AUDIT_LOG = BASE / "data" / "reading_room" / "audit.log"  # shared audit chain


import sys as _sys
_sys.path.insert(0, str(BASE / "scripts"))
from closed_loop_reading_room import audit as _audit  # the ONE audit chain


def _now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def fed_key(sensor: str, reading: dict) -> str:
    """Deterministic per-finding key (minute-bucketed): idempotent re-feeds."""
    payload = json.dumps({"s": sensor, "t": reading.get("type", ""),
                          "m": str(reading.get("message", ""))[:120],
                          "minute": reading.get("ts_minute", "")}, sort_keys=True)
    return hashlib.sha1(payload.encode()).hexdigest()[:16]


def _load_fed() -> set:
    if FED_FILE.exists():
        try:
            return set(json.loads(FED_FILE.read_text()))
        except Exception:
            return set()
    return set()


def _save_fed(fed: set):
    tmp = FED_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(sorted(fed)))
    os.replace(tmp, FED_FILE)


def export_web(causal, predictor) -> dict:
    """Export causal links + preempt history. Atomic; audited; gated."""
    try:
        from closed_loop_reading_room import gate
        ok, reason = gate()
        if not ok:
            return {"exported": False, "reason": reason}
        links = {k: {"cause": l.cause_sensor, "effect": l.effect_sensor,
                     "hits": l.hits, "misses": l.misses}
                 for k, l in causal.links.items()}
        history = list(getattr(predictor, "_preempt_history", []))[-500:]
        out = {"exported_at": _now(), "links": links, "preempt_history": history}
        tmp = STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, sort_keys=True))
        os.replace(tmp, STATE_FILE)
        _audit("PREDICTOR_EXPORT", links=len(links), history=len(history))
        return {"exported": True, "links": len(links), "history": len(history)}
    except Exception as e:
        _audit("ERROR", reason=f"predictor export: {e}")
        return {"exported": False, "reason": str(e)}


def load_web(causal, predictor) -> dict:
    """Load-merge into live structures (hits/misses add; history extends)."""
    if not STATE_FILE.exists():
        return {"loaded": False}
    try:
        data = json.loads(STATE_FILE.read_text())
        n = 0
        for k, rec in data.get("links", {}).items():
            if k in causal.links:
                causal.links[k].hits += rec.get("hits", 0)
                causal.links[k].misses += rec.get("misses", 0)
            else:
                from yp_autonomic.cortex.causal import CausalLink
                link = CausalLink(rec["cause"], rec["effect"])
                link.hits, link.misses = rec.get("hits", 0), rec.get("misses", 0)
                causal.links[k] = link
            n += 1
        hist = list(getattr(predictor, "_preempt_history", []))
        have = len(hist)
        for h in data.get("preempt_history", [])[-500:]:
            if h not in hist:
                hist.append(h)
        predictor._preempt_history = hist
        _audit("PREDICTOR_EXPORT", note="load", links=n,
               history_added=len(predictor._preempt_history) - have)
        return {"loaded": True, "links": n,
                "history_added": len(predictor._preempt_history) - have}
    except Exception as e:
        _audit("ERROR", reason=f"predictor load: {e}")
        return {"loaded": False, "reason": str(e)}


def ingest_guarded(causal, predictor, sensor: str, reading: dict) -> bool:
    """Idempotent ingest: skip finding-keys already fed (never double-count)."""
    key = fed_key(sensor, reading)
    fed = _load_fed()
    if key in fed:
        return False
    causal.ingest({**reading, "sensor": sensor})
    predictor.ingest(sensor, reading)
    fed.add(key)
    _save_fed(fed)
    return True
