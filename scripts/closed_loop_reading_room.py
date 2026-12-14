#!/usr/bin/env python3
"""The Closed Loop Main Reading Room — enterprise-grade, safety-first, on-demand
full-text pipeline (search -> fetch -> read -> learn -> search again).

Constitutional laws (violation = abort):
1. Exam sealed: no droplet paper ever fetched/moved/re-embedded. Dedup at the door.
2. Legal sources only: Unpaywall OA, arXiv, PMC OA subset. Paywalled = skip + log.
3. Manual/supervised until explicitly ruled otherwise. NO daemons.
4. Full text feeds autopoiesis/knowledge ONLY — never index/bench/encoder.
   Everything tagged excluded_from_bench=true.
5. Evidence before code at every stage.
6. Safety organs ship first and are tested before any fetch runs.

Stage 0: SAFETY CORE — circuit breaker, audit chain, kill switch,
atomic writes, hard caps. Built and tested before any fetching exists.
"""
import os
import sys
import json
import time
import hashlib
import datetime
import numpy as np
from pathlib import Path

BASE = Path("/Users/mac/yellow_phoenix")
SHELF = BASE / "data" / "reading_room"
TEXTS = SHELF / "texts"
AUDIT_LOG = SHELF / "audit.log"
BREAKER_FILE = SHELF / "breaker.json"
STOP_FILE = SHELF / "STOP"
MANIFEST = SHELF / "manifest.jsonl"
GRAPH_FILE = SHELF / "knowledge_graph.json"
FINGERPRINTS = SHELF / "fingerprints"
FED_FILE = SHELF / "fed.json"

# ---------- HARD CAPS (constants, not magic numbers) ----------
MAX_PDF_BYTES = 25 * 1024 * 1024        # 25 MB
MAX_TEXT_BYTES = 20 * 1024 * 1024       # 20 MB
MAX_FETCHES_PER_RUN = 10
REQUEST_TIMEOUT = 30                    # seconds
PER_DOMAIN_DELAY = 3.0                  # seconds between requests, same domain
SHELF_CAP_BYTES = 5 * 1024**3           # 5 GB total texts/
SHELF_CAP_WARN = 0.9                    # refuse new shelves past 90% of cap
MAX_REDIRECTS = 1
BREAKER_TRIP_FAILURES = 5               # consecutive fetch failures -> trip
EXAM_DB = BASE / "data" / "droplet_papers_106298.db"

for d in (SHELF, TEXTS, FINGERPRINTS):
    d.mkdir(parents=True, exist_ok=True)

# ============================ AUDIT CHAIN ============================
# Append-only. audit() is the ONLY writer. One JSON line per action.

_AUDIT_ACTIONS = {
    "RESOLVE", "FETCH", "SHELVE", "REFUSE_EXAM", "SKIP_PAYWALLED", "SKIP_UNAVAILABLE", "CONVERT",
    "DELETE_PDF", "BREAKER_TRIP", "BREAKER_RESET", "KILL_SWITCH", "CAP_HIT",
    "ERROR", "ORPHAN_REMOVED", "IDEMPOTENT", "TEST", "SEED_GRAPH", "GRAPH_EXPORT", "FINGERPRINT", "PREDICTOR_EXPORT", "NEIGHBORS",
}

def audit(action: str, **fields) -> None:
    if action not in _AUDIT_ACTIONS:
        raise ValueError(f"unknown audit action: {action}")
    rec = {
        "ts": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "action": action,
        "pid": os.getpid(),
        "breaker": breaker_state()["state"],
    }
    rec.update(fields)
    line = json.dumps(rec, sort_keys=True)
    fd = os.open(str(AUDIT_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (line + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)

# ============================ CIRCUIT BREAKER ============================

def _breaker_read() -> dict:
    if not BREAKER_FILE.exists():
        return {"state": "CLOSED", "consecutive_failures": 0}
    try:
        return json.loads(BREAKER_FILE.read_text())
    except Exception:
        return {"state": "OPEN", "reason": "breaker file unreadable (corrupt)"}

def _atomic_write_json(path: Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, path)

def breaker_state() -> dict:
    return _breaker_read()

def _record_failure(reason: str) -> dict:
    st = _breaker_read()
    st["consecutive_failures"] = st.get("consecutive_failures", 0) + 1
    if st["consecutive_failures"] >= BREAKER_TRIP_FAILURES:
        st = {"state": "OPEN", "tripped_at": _now(), "reason": reason,
              "consecutive_failures": st["consecutive_failures"]}
        _atomic_write_json(BREAKER_FILE, st)
        audit("BREAKER_TRIP", reason=reason, consecutive_failures=st["consecutive_failures"])
    else:
        _atomic_write_json(BREAKER_FILE, st)
    return st

def _record_success() -> None:
    st = _breaker_read()
    if st.get("consecutive_failures"):
        st["consecutive_failures"] = 0
        _atomic_write_json(BREAKER_FILE, st)

def _trip_hard(reason: str) -> None:
    st = {"state": "OPEN", "tripped_at": _now(), "reason": reason,
          "consecutive_failures": _breaker_read().get("consecutive_failures", 0)}
    _atomic_write_json(BREAKER_FILE, st)
    audit("BREAKER_TRIP", reason=reason, hard=True)

def breaker_reset() -> None:
    """Manual only: delete breaker.json via this helper after reading why."""
    if BREAKER_FILE.exists():
        old = _breaker_read()
        BREAKER_FILE.unlink()
        audit("BREAKER_RESET", previous_reason=old.get("reason", "unknown"))

def _now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

# ============================ KILL SWITCH ============================

def kill_switch_active() -> bool:
    return STOP_FILE.exists()

# ============================ GATE (checked at entry of every path) ============================

def gate() -> tuple:
    """Returns (ok, reason). Every fetch/shelve path MUST pass this first."""
    if kill_switch_active():
        audit("KILL_SWITCH", reason="STOP file present")
        return False, "kill switch active (STOP file present)"
    st = _breaker_read()
    if st.get("state") == "OPEN":
        audit("CAP_HIT" if "cap" in str(st.get("reason", "")).lower() else "ERROR",
              reason=f"breaker OPEN: {st.get('reason')}")
        return False, f"breaker OPEN: {st.get('reason')}"
    return True, ""

# ============================ ATOMIC WRITES + CONSISTENCY ============================

def safe_pid(pid: str) -> str:
    """Filesystem-safe filename stem for a pid (slashes/colons mapped)."""
    return "".join(ch if (ch.isalnum() or ch in "._-") else "_" for ch in pid)

def atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_suffix(".txt.tmp")
    with open(tmp, "w") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)

def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()

def _manifest_read() -> list:
    if not MANIFEST.exists():
        return []
    out = []
    with open(MANIFEST) as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out

def _manifest_append(rec: dict) -> None:
    lines = [json.dumps(r, sort_keys=True) for r in _manifest_read()]
    lines.append(json.dumps(rec, sort_keys=True))
    tmp = MANIFEST.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(lines) + "\n")
    os.replace(tmp, MANIFEST)

def _manifest_remove(pid: str) -> None:
    lines = [json.dumps(r, sort_keys=True) for r in _manifest_read() if r.get("pid") != pid]
    tmp = MANIFEST.with_suffix(".jsonl.tmp")
    tmp.write_text("\n".join(lines) + ("\n" if lines else ""))
    os.replace(tmp, MANIFEST)

def shelf_bytes() -> int:
    total = 0
    for p in TEXTS.glob("*.txt"):
        total += p.stat().st_size
    return total

def check_consistency() -> list:
    """manifest<->text consistency; repair orphans (text without manifest line)."""
    repairs = []
    entries = {r["pid"]: r for r in _manifest_read()}
    for p in TEXTS.glob("*.txt"):
        pid = p.stem
        if pid not in entries and pid not in {safe_pid(e) for e in entries}:
            p.unlink()
            repairs.append(pid)
            audit("ORPHAN_REMOVED", pid=pid, reason="text without manifest line")
    for pid in list(entries):
        if not (TEXTS / f"{pid}.txt").exists() and not (TEXTS / f"{safe_pid(pid)}.txt").exists():
            _manifest_remove(pid)
            repairs.append(pid)
            audit("ORPHAN_REMOVED", pid=pid, reason="manifest line without text")
    return repairs

# ============================ STAGE 1: SHELF + EXAM GATE ============================

_exam_cache = None

def load_exam_ids() -> set:
    """Canonical sealed-exam id set (droplet_papers_106298.db, per exm_load_droplets.py)."""
    global _exam_cache
    if _exam_cache is not None:
        return _exam_cache
    import sqlite3
    conn = sqlite3.connect(f"file:{EXAM_DB}?mode=ro", uri=True)
    _exam_cache = {r[0] for r in conn.execute("SELECT id FROM papers")}
    conn.close()
    return _exam_cache

def is_exam(pid: str) -> bool:
    return pid in load_exam_ids()

def shelve(pid: str, source: str, oa_url: str, text: str) -> tuple:
    ok, reason = gate()
    if not ok:
        return False, reason
    if is_exam(pid):
        audit("REFUSE_EXAM", pid=pid, source=source)
        return False, "exam paper — sealed"
    if len(text.encode()) > MAX_TEXT_BYTES:
        _trip_hard(f"oversize text {pid}")
        return False, "oversize text"
    cap = shelf_bytes()
    if cap >= SHELF_CAP_BYTES * SHELF_CAP_WARN:
        audit("CAP_HIT", pid=pid, shelf_bytes=cap, cap=SHELF_CAP_BYTES)
        return False, "shelf cap reached"
    existing = {r["pid"]: r for r in _manifest_read()}
    if pid in existing:
        audit("IDEMPOTENT", pid=pid)
        return True, "already shelved (idempotent)"
    atomic_write_text(TEXTS / f"{safe_pid(pid)}.txt", text)
    _manifest_append({"pid": pid, "source": source, "oa_url": oa_url,
                      "sha256": _sha256_text(text), "bytes": len(text.encode()),
                      "shelved_at": _now(), "excluded_from_bench": True})
    audit("SHELVE", pid=pid, source=source, sha256=_sha256_text(text), bytes=len(text.encode()))
    _record_success()
    return True, "shelved"

def unshelve(pid: str) -> None:
    p = TEXTS / f"{pid}.txt"
    if p.exists():
        p.unlink()
    _manifest_remove(pid)
    audit("TEST", pid=pid, note="removed cleanly")

def stats() -> dict:
    repairs = check_consistency()
    entries = _manifest_read()
    pids = {safe_pid(r["pid"]) for r in entries}
    txts = {p.stem for p in TEXTS.glob("*.txt")}
    # 2026-12-14 fix: previously reported False whenever THIS call repaired an orphan,
    # even though the shelf was consistent after the repair.
    consistent = (len(entries) == len(pids)) and (pids == txts)
    return {
        "shelved": len(entries),
        "shelf_bytes": shelf_bytes(),
        "breaker": breaker_state(),
        "consistency_ok": consistent,
        "repairs_this_call": len(repairs),
        "kill_switch": kill_switch_active(),
    }



# ============================ TASK 1+2: GRAPH PERSISTENCE + FINGERPRINTS ============================

def export_graph(ks) -> dict:
    """FULL graph export (every entity, every relation) — atomic tmp+rename."""
    entities = {}
    n_rel = 0
    for name, e in ks.graph.items():
        rels = {rel: sorted(tails) for rel, tails in e.get("connections", {}).items()}
        n_rel += sum(len(t) for t in rels.values())
        entities[name] = {"kind": e.get("type", "concept"),
                          "sources": e.get("sources", 0),
                          "relations": rels}
    out = {"exported_at": _now(), "seeded": getattr(ks, "seeded", False),
           "entities": entities}
    tmp = GRAPH_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(out, sort_keys=True))
    os.replace(tmp, GRAPH_FILE)
    audit("GRAPH_EXPORT", entities=len(entities), relations=n_rel)
    return {"entities": len(entities), "relations": n_rel}

def load_graph(ks) -> dict:
    """Load sidecar into ks.graph (lists -> sets). Merge-base semantics."""
    if not GRAPH_FILE.exists():
        return {"entities": 0, "relations": 0, "loaded": False}
    data = json.loads(GRAPH_FILE.read_text())
    n_rel = 0
    for name, e in data.get("entities", {}).items():
        conns = {}
        for rel, tails in e.get("relations", {}).items():
            conns[rel] = set(tails)
            n_rel += len(tails)
        ks.graph[name] = {"type": e.get("kind", "concept"),
                          "connections": conns,
                          "sources": e.get("sources", 0),
                          "first_seen": 0}
    ks.seeded = True
    return {"entities": len(ks.graph), "relations": n_rel, "loaded": True}

def encode_shelf_text(pid: str, text: str) -> dict:
    """Semantic fingerprint via yp_bridge.encode (CONFIRMED REAL, yp_bridge.py L75).
    Atomic per-pid JSON. Failure: audit ERROR + breaker count, feed continues."""
    try:
        from yp_bridge import MiniLMITQHasher
        vec = MiniLMITQHasher(itq_path="data/itq_model_512_fixed.npz").encode(text)
        v = [round(float(x), 6) for x in vec]
        rec = {"pid": pid, "sha256": _sha256_text(text), "dim": len(v), "vec": v}
        tmp = FINGERPRINTS / f"{safe_pid(pid)}.json.tmp"
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, FINGERPRINTS / f"{safe_pid(pid)}.json")
        audit("FINGERPRINT", pid=pid, dim=len(v))
        return {"ok": True, "dim": len(v)}
    except Exception as e:
        _record_failure(f"fingerprint {pid}: {e}")
        audit("ERROR", pid=pid, reason=f"fingerprint: {e}")
        return {"ok": False, "error": str(e)}

if __name__ == "__main__":
    print(json.dumps({k: v for k, v in globals().items()
                      if k.startswith("MAX_") or k.startswith("SHELF_CAP")
                      or k in ("REQUEST_TIMEOUT", "PER_DOMAIN_DELAY", "MAX_REDIRECTS",
                               "BREAKER_TRIP_FAILURES")}, indent=1))
    print(json.dumps(stats(), indent=1))

# ============================ STAGE 2: FETCHER + CONVERTER ============================
import shutil
import subprocess as sp
import urllib.request
import urllib.parse
import tempfile

UA = "YellowPhoenix-ReadingRoom/0.1 (research; mailto:yellowphoenix369@hotmail.com)"
_last_domain_ts: dict = {}

def resolve_oa_location(pid: str, idtype: str):
    """Returns (url, reason). None+paywalled for DOIs with no OA location."""
    audit("RESOLVE", pid=pid, idtype=idtype)
    if idtype == "arxiv":
        return f"https://arxiv.org/pdf/{pid}", "arxiv"
    if idtype == "doi":
        api = (f"https://api.unpaywall.org/v2/{urllib.parse.quote(pid)}"
               f"?email=yellowphoenix369@hotmail.com")
        try:
            with urllib.request.urlopen(api, timeout=REQUEST_TIMEOUT) as r:
                data = json.loads(r.read().decode())
            best = data.get("best_oa_location") or {}
            url = best.get("url_for_pdf") or best.get("url")
            if not url:
                audit("SKIP_PAYWALLED", pid=pid, reason="no OA location")
                return None, "paywalled"
            return url, "unpaywall"
        except Exception as e:
            audit("ERROR", pid=pid, reason=f"unpaywall: {e}")
            return None, f"resolve error: {e}"
    if idtype == "pmc":
        return f"https://www.ebi.ac.uk/europepmc/webservices/rest/{pid}/fullTextXML", "pmc"
    audit("ERROR", pid=pid, reason=f"unknown idtype {idtype}")
    return None, f"unknown idtype {idtype}"

def fetch_pdf(url: str, pid: str = "") -> tuple:
    """Returns (path_or_None, reason). Enforces caps, throttle, redirects."""
    ok, reason = gate()
    if not ok:
        return None, reason
    if not url.startswith(("https://", "http://")):
        _trip_hard(f"non-http scheme: {url}")
        return None, "non-http scheme"
    domain = urllib.parse.urlparse(url).netloc
    delay = PER_DOMAIN_DELAY - (time.time() - _last_domain_ts.get(domain, 0))
    if delay > 0:
        time.sleep(delay)
    _last_domain_ts[domain] = time.time()

    current, redirects = url, 0
    while True:
        req = urllib.request.Request(current, headers={"User-Agent": UA})
        try:
            resp = urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT)
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307) and redirects < MAX_REDIRECTS:
                loc = e.headers.get("Location", "")
                if urllib.parse.urlparse(loc).netloc != domain:
                    _trip_hard(f"cross-domain redirect: {loc}")
                    audit("ERROR", reason=f"cross-domain redirect to {loc}")
                    return None, "cross-domain redirect"
                current, redirects = loc, redirects + 1
                continue
            if e.code in (403, 404, 410):
                # 2026-12-14 fix: a missing/paywalled paper is NOT a source outage.
                # Previously five 404s in a row tripped the global breaker on Dec 8
                # and silently paralyzed all autonomous paper intake.
                audit("SKIP_UNAVAILABLE", pid=pid, reason=f"HTTP {e.code} for {url}")
                return None, f"HTTP {e.code} unavailable"
            _record_failure(f"HTTP {e.code} for {url}")
            audit("ERROR", reason=f"HTTP {e.code}")
            return None, f"HTTP {e.code}"
        except Exception as e:
            _record_failure(f"fetch {url}: {e}")
            audit("ERROR", reason=f"fetch: {e}")
            return None, f"fetch error: {e}"
        break

    cl = resp.headers.get("Content-Length")
    if cl and int(cl) > MAX_PDF_BYTES:
        _trip_hard(f"oversize content-length {cl}")
        resp.close()
        return None, "oversize"
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".pdf")
    got = 0
    try:
        while True:
            chunk = resp.read(1 << 16)
            if not chunk:
                break
            got += len(chunk)
            if got > MAX_PDF_BYTES:
                _trip_hard(f"oversize body {got}")
                tmp.close()
                os.unlink(tmp.name)
                return None, "oversize body"
            tmp.write(chunk)
    finally:
        resp.close()
        tmp.close()
    _record_success()
    audit("FETCH", pid=pid, url=url, bytes=got)
    return tmp.name, "ok"

def pdf_to_text(pdf_path: str, pid: str = "") -> str:
    pdftotext = shutil.which("pdftotext")
    if pdftotext:
        r = sp.run([pdftotext, pdf_path, "-"], capture_output=True, text=True, timeout=120)
        if r.returncode == 0 and r.stdout.strip():
            audit("CONVERT", pid=pid, tool="pdftotext", chars=len(r.stdout))
            return r.stdout
    try:
        from pypdf import PdfReader
        reader = PdfReader(pdf_path)
        text = "\n".join((pg.extract_text() or "") for pg in reader.pages)
        if text.strip():
            audit("CONVERT", pid=pid, tool="pypdf", chars=len(text))
            return text
    except ImportError:
        raise RuntimeError("no converter available (pdftotext failed, pypdf missing)")
    audit("CONVERT", pid=pid, tool="none", chars=0)
    return ""

def deep_fetch(pid: str, idtype: str) -> tuple:
    ok, reason = gate()
    if not ok:
        return False, reason
    if is_exam(pid):
        audit("REFUSE_EXAM", pid=pid, idtype=idtype)
        return False, "exam paper — sealed"
    url, why = resolve_oa_location(pid, idtype)
    if not url:
        return False, why
    pdf, why = fetch_pdf(url, pid=pid)
    if not pdf:
        return False, why
    try:
        text = pdf_to_text(pdf, pid=pid)
        if len(text.encode()) < 1024:
            return False, "text <1KB (image-only or empty PDF?)"
        ok2, why2 = shelve(pid, idtype, url, text)
        return ok2, why2 if ok2 else why2
    finally:
        if os.path.exists(pdf):
            os.unlink(pdf)
            audit("DELETE_PDF", pid=pid)

# ============================ STAGE 3: SELECTOR v1 + BOUNDED BATCH ============================

def pick_from_search(query: str, k: int = 5) -> list:
    """Suggestion only. Returns k items via the engine's own search pattern."""
    from scripts.phoenix_bench_api import ScaleEngine
    eng = ScaleEngine()
    embs, _, _ = eng._get_engine("1m")
    q = eng._get_model().encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    results = eng.search_hybrid_by_embedding(q, k=k * 3, scale="1m")[:k]
    shelved = {r["pid"] for r in _manifest_read()}
    out = []
    for score, (pid, meta) in results:
        idtype = "arxiv" if str(pid).startswith(("astro-ph", "hep-", "arxiv")) or "/" in str(pid) else "doi"
        out.append({"pid": str(pid), "idtype": idtype, "title": (meta or "")[:80],
                    "score": round(float(score), 4), "already_shelved": str(pid) in shelved})
    return out

def fetch_batch(items: list, limit: int = MAX_FETCHES_PER_RUN) -> dict:
    ok, reason = gate()
    if not ok:
        return {"refused": reason}
    summary = {"attempted": 0, "shelved": 0, "paywalled": 0, "unavailable": 0, "failed": 0, "cap_refused": 0}
    for it in items:
        if summary["attempted"] >= limit:
            audit("CAP_HIT", reason=f"run cap {limit}")
            summary["cap_refused"] += 1
            continue
        summary["attempted"] += 1
        ok, why = deep_fetch(it["pid"], it.get("idtype", "arxiv"))
        if ok:
            summary["shelved"] += 1
        elif why == "paywalled":
            summary["paywalled"] += 1
        elif str(why).startswith(("HTTP 403", "HTTP 404", "HTTP 410")):
            summary["unavailable"] += 1
        else:
            summary["failed"] += 1
    summary["breaker"] = breaker_state().get("state")
    return summary

# ============================ SELECTOR V2: TASTE LOG + AUTO-SUGGEST ============================
QUERY_LOG = SHELF / "query_log.jsonl"

def _query_log_append(rec: dict) -> None:
    fd = os.open(str(QUERY_LOG), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(fd, (json.dumps(rec, sort_keys=True) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)

def pick_from_search(query: str, k: int = 5) -> list:
    """Suggestion only (v2: every call logged for taste learning)."""
    from scripts.phoenix_bench_api import ScaleEngine
    eng = ScaleEngine()
    embs, _, _ = eng._get_engine("1m")
    q = eng._get_model().encode([query], convert_to_numpy=True, normalize_embeddings=True)[0]
    results = eng.search_hybrid_by_embedding(q, k=k * 3, scale="1m")[:k]
    shelved = {r["pid"] for r in _manifest_read()}
    out = []
    for score, (pid, meta) in results:
        idtype = "arxiv" if str(pid).startswith(("astro-ph", "hep-", "arxiv")) or "/" in str(pid) else "doi"
        out.append({"pid": str(pid), "idtype": idtype, "title": (meta or "")[:80],
                    "score": round(float(score), 4), "already_shelved": str(pid) in shelved})
    _query_log_append({"ts": _now(), "query": query,
                       "returned_pids": [p["pid"] for p in out]})
    return out

def suggest_auto(k: int = 5) -> list:
    """Taste-ranked suggestions from the query log. SUGGESTION ONLY — never fetches."""
    if not QUERY_LOG.exists():
        return []
    counts = {}
    with open(QUERY_LOG) as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            for pid in rec.get("returned_pids", []):
                counts[pid] = counts.get(pid, 0) + 1
    shelved = {r["pid"] for r in _manifest_read()}
    exam = load_exam_ids()
    ranked = sorted(counts.items(), key=lambda kv: -kv[1])
    out = []
    for pid, n in ranked:
        if len(out) >= k:
            break
        import sqlite3
        conn = sqlite3.connect(f"file:{BASE / 'data' / 'phoenix_arxiv_1m.db'}?mode=ro", uri=True)
        row = conn.execute("SELECT id FROM papers WHERE rowid=?", (int(pid) + 1,)).fetchone() if str(pid).isdigit() else None
        conn.close()
        if not row:
            continue
        heart_id = row[0]
        arxiv_id = heart_id.split("arxiv1m:")[-1]
        if (heart_id in shelved or arxiv_id in shelved or heart_id in exam
                or arxiv_id in exam or is_exam(heart_id) or is_exam(arxiv_id)):
            continue
        out.append({"pid": arxiv_id, "heart_id": heart_id, "hits": n})
    return out

# ============================ NEIGHBORHOOD LINKER (763) ============================
ISM_PATH = BASE / "data" / "real_5m.ism"
NEIGHBORS_FILE = SHELF / "neighbors.jsonl"
NEIGHBOR_CAP = 2_000_000  # first N hashes if store is larger (documented)

def load_ism_hashes(path: Path = None):
    """Raw ISM: u64 count + count*64B hashes + count*u64 ids. Memmap, no full load."""
    import struct
    path = path or ISM_PATH
    n = struct.unpack("<Q", path.open("rb").read(8))[0]
    n = min(n, NEIGHBOR_CAP)
    hashes = np.memmap(path, dtype=np.uint8, mode="r", offset=8, shape=(n, 64))
    ids = np.memmap(path, dtype="<u8", mode="r", offset=8 + n * 64, shape=(n,))
    return hashes, ids, n

def compute_neighbors(pid: str, k: int = 5) -> list:
    """Top-k heart neighbors for a shelved pid via its 512-bit fingerprint."""
    fp_file = FINGERPRINTS / f"{safe_pid(pid)}.json"
    if not fp_file.exists():
        raise FileNotFoundError(f"no fingerprint for {pid}")
    fp = np.array(json.loads(fp_file.read_text())["vec"], dtype=np.uint8)
    hashes, ids, n = load_ism_hashes()
    best = []
    CH = 250_000
    for lo in range(0, n, CH):
        hi = min(lo + CH, n)
        bits = np.unpackbits(np.asarray(hashes[lo:hi]), axis=1)
        d = (bits != fp).sum(axis=1)
        idx = np.argpartition(d, k)[:k]
        for i in idx:
            best.append((int(d[i]), int(ids[lo + i])))
        best = sorted(best)[:k]
    out = [{"heart_id": int(h), "hamming": int(dist)} for dist, h in best]
    audit("NEIGHBORS", pid=pid, neighbors=len(out), top_hamming=out[0]["hamming"] if out else None)
    return out

def write_neighbors() -> dict:
    done = 0
    tmp = NEIGHBORS_FILE.with_suffix(".jsonl.tmp")
    with open(tmp, "w") as f:
        for rec in _manifest_read():
            nb = compute_neighbors(rec["pid"])
            f.write(json.dumps({"pid": rec["pid"], "neighbors": nb}, sort_keys=True) + "\n")
            done += 1
    os.replace(tmp, NEIGHBORS_FILE)
    return {"pids": done}
