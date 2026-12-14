#!/usr/bin/env python3
"""pre_llm_precedent.py — 0-token pre-LLM gate (user word 2026-12-14).

Scan + Read + Wire (Complete-Inventory Law — nothing rebuilt from scratch):
  1. Alfred 2.0 `CorticalMesh` (alfred-v2-old-mac-backup/phase3_limbic_gateway.py:37-124):
     deterministic 128-d char-trigram vector + SQLite cosine lookup (<50MB RAM, 0 model boot).
  2. Yellow SAH dormant beacon index (`data/sah_beacon_index.bin`, 6,240 beacons) via `libpams.so`
     FFI (`yp_beacon_index_load` / `yp_beacon_index_search`) + `itq_model_beacon_era_512.npz`.
  3. Yellow own library + learnings DB + knowledge graph:
     `data/yp_autonomic.db` (`learnings`), `data/reading_room/knowledge_graph.json`,
     `data/research_campaign/ledger.jsonl`.

Safety law: ONLY plans that COMPILED and ran the sandbox (`validated = 1`) with the SAME lane +
SAME target file + cosine >= 0.90 + token Jaccard >= 0.55 + SAH Hamming <= 140 can bypass the LLM.
Failed/untested plans NEVER bypass (they are kept only as negative lessons).
"""
import ctypes
import hashlib
import json
import os
import re
import sqlite3
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
CAMP = ROOT / "data" / "research_campaign"
DB_PATH = CAMP / "cortical_plans.db"
KG_PATH = ROOT / "data" / "reading_room" / "knowledge_graph.json"
AUTONOMIC_DB = ROOT / "data" / "yp_autonomic.db"
SAH_BIN = ROOT / "data" / "sah_beacon_index.bin"
SAH_DOC_MAP = ROOT / "data" / "sah_beacon_doc_map.json"
SAH_ITQ = ROOT / "data" / "itq_model_beacon_era_512.npz"
LIBPAMS = ROOT / "target" / "release" / "libpams.so"

COSINE_MIN = 0.90
JACCARD_MIN = 0.55
SAH_HAMMING_MAX = 140
STOP = {"the", "and", "for", "with", "that", "this", "from", "into", "using", "use", "per", "via", "only"}


def _card_text(card: dict) -> str:
    return " ".join(str(card.get(k, "")) for k in (
        "name", "rival", "target_rust_file", "mechanism", "impl_sketch"))[:1500]


def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-z0-9_]{3,}", text.lower()) if t not in STOP}


def _embed_128(text: str) -> list:
    """Alfred 2.0 CorticalMesh._embed — exact char-trigram 128-d vector."""
    vec = [0.0] * 128
    t = text.lower()[:1000]
    for i in range(len(t) - 2):
        idx = ord(t[i]) % 64 + ord(t[i + 1]) % 32 + ord(t[i + 2]) % 32
        vec[idx] += 1.0
    norm = sum(x * x for x in vec) ** 0.5
    return [x / norm if norm > 0 else 0.0 for x in vec]


_ITQ_CACHE = {}


def _sah_hash(text: str):
    """SAH era ITQ 512-bit hash via deterministic 384-d char-trigram projection (no MiniLM boot)."""
    try:
        import numpy as np
        if "proj" not in _ITQ_CACHE:
            with np.load(SAH_ITQ) as d:
                proj = d["proj"] if "proj" in d else (d["W"] @ d["R"])
                _ITQ_CACHE["mean"] = np.array(d["mean"], dtype=np.float64)
                _ITQ_CACHE["proj"] = np.array(proj, dtype=np.float64)
        mean, proj = _ITQ_CACHE["mean"], _ITQ_CACHE["proj"]
        vec = np.zeros(384, dtype=np.float64)
        t = text.lower()[:1000]
        for i in range(len(t) - 2):
            vec[(ord(t[i]) * 131 + ord(t[i + 1]) * 17 + ord(t[i + 2])) % 384] += 1.0
        n = np.linalg.norm(vec)
        if n == 0:
            return None
        v = ((vec / n) - mean) @ proj
        return np.packbits((v >= 0).astype(np.uint8)).tobytes()
    except Exception:
        return None


def _hamming(a: bytes, b: bytes) -> int:
    return sum(bin(x ^ y).count("1") for x, y in zip(a, b))


_SAH = {"ready": False, "tried": False, "doc_map": {}}


def _sah_search(q_hash: bytes, k: int = 3) -> list:
    """Query SAH dormant beacon index via libpams FFI (same ABI as yp_bridge._beacon_search)."""
    if not _SAH["tried"]:
        _SAH["tried"] = True
        try:
            lib = ctypes.CDLL(str(LIBPAMS))
            lib.yp_beacon_index_load.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
            lib.yp_beacon_index_load.restype = ctypes.c_int
            p = str(SAH_BIN).encode()
            if lib.yp_beacon_index_load(p, len(p)) == 0:
                lib.yp_beacon_index_search.argtypes = [
                    ctypes.c_char_p, ctypes.c_size_t, ctypes.c_uint32,
                    ctypes.POINTER(ctypes.c_uint32), ctypes.POINTER(ctypes.c_uint32),
                    ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_uint32)]
                lib.yp_beacon_index_search.restype = ctypes.c_int
                _SAH["lib"] = lib
                _SAH["ready"] = True
                if SAH_DOC_MAP.exists():
                    _SAH["doc_map"] = json.loads(SAH_DOC_MAP.read_text())
        except Exception:
            _SAH["ready"] = False
    if not _SAH["ready"] or not q_hash:
        return []
    ids = (ctypes.c_uint32 * k)()
    dists = (ctypes.c_uint32 * k)()
    tags = (ctypes.c_uint8 * k)()
    cnt = ctypes.c_uint32(0)
    rc = _SAH["lib"].yp_beacon_index_search(q_hash, 64, k, ids, dists, tags, ctypes.byref(cnt))
    if rc != 0:
        return []
    out = []
    for i in range(cnt.value):
        doc = _SAH["doc_map"].get(str(ids[i]), {})
        out.append({"id": int(ids[i]), "hamming": int(dists[i]), "tag": int(tags[i]),
                    "title": doc.get("title", "")})
    return out


_DB_READY = {"ok": False}


def _conn():
    CAMP.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(str(DB_PATH), timeout=5)
    if not _DB_READY["ok"]:
        c.execute("""CREATE TABLE IF NOT EXISTS plan_embeddings (
            id TEXT PRIMARY KEY, text_hash TEXT UNIQUE, card_name TEXT, lane TEXT, target_file TEXT,
            content TEXT, embedding TEXT, sah_hash TEXT, plan_json TEXT,
            validated INTEGER DEFAULT 0, verdict TEXT DEFAULT "", timestamp REAL, access_count INTEGER DEFAULT 0)""")
        c.commit()
        _DB_READY["ok"] = True
    return c


def lookup_validated_plan(card: dict):
    """0-token pre-LLM bypass (Alfred LimbicGateway + SAH beacon gate). Returns plan dict or None."""
    if card.get("_is_pair") or card.get("_parent_hint"):
        return None
    t0 = time.monotonic()
    text = _card_text(card)
    lane = "build" if "pq_vamana.rs" in str(card.get("target_rust_file", "")) else "query"
    target = str(card.get("target_rust_file") or "")
    emb = _embed_128(text)
    toks = _tokens(text)
    qh = _sah_hash(text)
    try:
        with _conn() as c:
            rows = c.execute(
                "SELECT id, card_name, lane, target_file, content, embedding, sah_hash, plan_json "
                "FROM plan_embeddings WHERE validated = 1 ORDER BY timestamp DESC LIMIT 200").fetchall()
    except Exception:
        return None
    best = None
    for rid, cname, rlane, rtarget, rcontent, remb, rsah, rplan in rows:
        if rlane != lane:
            continue
        if target and rtarget and target != rtarget:
            continue
        sim = sum(x * y for x, y in zip(emb, json.loads(remb)))
        if sim < COSINE_MIN:
            continue
        rtoks = _tokens(rcontent)
        jac = len(toks & rtoks) / max(1, len(toks | rtoks))
        if jac < JACCARD_MIN:
            continue
        ham = _hamming(qh, bytes.fromhex(rsah)) if (qh and rsah) else 999
        if ham > SAH_HAMMING_MAX:
            continue
        if best is None or sim > best[0]:
            best = (sim, ham, rid, cname, rplan)
    if best is None:
        return None
    sim, ham, rid, cname, rplan = best
    with _conn() as c:
        c.execute("UPDATE plan_embeddings SET access_count = access_count + 1 WHERE id = ?", (rid,))
    plan = json.loads(rplan)
    plan["_cache_source"] = "cortical_sah_bypass"
    plan["_cache_meta"] = {"matched_card": cname, "cosine": round(sim, 4), "sah_hamming": ham,
                           "latency_ms": round((time.monotonic() - t0) * 1000, 2), "llm_tokens": 0}
    return plan


def library_context(card: dict) -> str:
    """Consult SAH 6,240-beacon index + Yellow knowledge graph + learnings DB BEFORE any LLM call."""
    text = _card_text(card)
    lines = []
    hits = _sah_search(_sah_hash(text), k=3)
    if hits:
        parts = []
        for h in hits:
            s = "tag=%d hamming=%d" % (h["tag"], h["hamming"])
            if h["title"]:
                s += " title=" + h["title"][:60]
            parts.append(s)
        lines.append("- SAH spectral beacons: " + "; ".join(parts))
    try:
        if KG_PATH.exists():
            ents = json.loads(KG_PATH.read_text()).get("entities", {})
            toks = _tokens(text)
            matched = []
            for name, e in ents.items():
                nt = _tokens(name)
                if nt and (nt <= toks or any(len(w) > 4 and w in text.lower() for w in nt)):
                    rels = ["%s->%s" % (r, ", ".join(v[:2])) for r, v in (e.get("relations") or {}).items() if v]
                    matched.append((int(e.get("sources", 0)), "%s (%s): %s" % (name, e.get("kind", ""), "; ".join(rels[:2]))))
            for _, s in sorted(matched, reverse=True)[:3]:
                lines.append("- KG entity: " + s)
    except Exception:
        pass
    try:
        db = sqlite3.connect("file:%s?mode=ro" % AUTONOMIC_DB, uri=True, timeout=2)
        rows = db.execute(
            "SELECT category, action_type, attempts, successes, success_rate FROM learnings "
            "WHERE sensor IN ('research_campaign', 'scientist', 'study') OR category LIKE '%mechanism%' "
            "ORDER BY attempts DESC LIMIT 5").fetchall()
        db.close()
        for cat, act, att, suc, rate in rows:
            lines.append("- learnings DB: %s:%s -> %s/%s succeeded (%.2f)" % (cat, act, suc, att, rate))
    except Exception:
        pass
    if not lines:
        return ""
    return ("OWN LIBRARY + SAH + LEARNINGS DB (consulted 0-token BEFORE LLM; prefer proven paths, "
            "do not repeat failures):\n" + "\n".join(lines))


def store_draft(card: dict, plan: dict):
    if plan.get("_skip"):
        return
    text = _card_text(card)
    target = (plan.get("target_files") or [card.get("target_rust_file") or ""])[0]
    th = hashlib.md5(text.encode()).hexdigest()
    qh = _sah_hash(text)
    clean_plan = {k: v for k, v in plan.items() if not k.startswith("_cache")}
    try:
        with _conn() as c:
            prev = c.execute(
                "SELECT validated, verdict, access_count FROM plan_embeddings WHERE text_hash = ?", (th,)
            ).fetchone()
            val, verd, acc = prev if prev else (0, "", 0)
            c.execute(
                "INSERT OR REPLACE INTO plan_embeddings "
                "(id, text_hash, card_name, lane, target_file, content, embedding, sah_hash, plan_json, validated, verdict, timestamp, access_count) "
                "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (th, th, card.get("name", ""), plan.get("lane", "query"), target, text,
                 json.dumps(_embed_128(text)), qh.hex() if qh else "", json.dumps(clean_plan),
                 val, verd, time.time(), acc))
    except Exception:
        pass


def mark_validated(card_name: str, compiled_ok: bool, verdict: str):
    try:
        with _conn() as c:
            c.execute("UPDATE plan_embeddings SET validated = ?, verdict = ? WHERE card_name = ?",
                      (1 if compiled_ok else -1, verdict, card_name))
    except Exception:
        pass
