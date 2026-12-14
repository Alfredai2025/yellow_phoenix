#!/usr/bin/env python3
"""Gated harvesters for the dormant research APIs (mastery-2, 2026-12-03).

User word: "que them behind today's fluid work." Wakes SemanticScholar
(citation/venue metadata) and HAL (open-access fulltext links) — plus a
metadata-only hf-mirror probe — THROUGH the reading room's constitution,
never raw:

- every call passes rm.gate() (breaker + STOP file) first;
- https ONLY and a hard API-host allowlist (below) — anything else is
  audited ERROR and dropped BEFORE any socket opens (a programming guard:
  no breaker trip, no network);
- per-domain throttle (rm.PER_DOMAIN_DELAY), rm.REQUEST_TIMEOUT, a 2MB
  response cap (oversize trips the hard breaker, same as fetch_pdf);
- successes/failures feed the room's breaker (_record_success/_record_failure);
- every action lands in the room's audit.log using its EXISTING action
  vocabulary (FETCH / ERROR / REFUSE_EXAM / CAP_HIT / TEST);
- sealed sets are never touched: pids in enforce_quarantine or the room's
  exam set are REFUSE_EXAM'd before any call;
- harvest_europepmc.py's pattern: bounded batches, quarantine filter,
  audited, INSERT-or-append idempotence (jsonl rows keyed by pid+type).

Output: data/reading_room/api_metadata.jsonl — one JSON row per finding
({type: s2_meta|hal_oa|hf_mirror_probe, ...}). These are LEADS, not
shelved papers: hal_oa rows carry open-access URLs the room's own
deep_fetch can later fetch through the full PDF constitution.

SiliconFlow embeddings: SKIPPED by design (API cost at corpus scale) —
noted as a future option, not wired.

--verify: one small live gated call per API + the quarantine and
allowlist refusals demonstrated (no breaker damage), audit tail printed.
"""
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import closed_loop_reading_room as rm  # the constitution (gate/breaker/audit)
from enforce_quarantine import is_quarantined

OUT = REPO_ROOT / "data" / "reading_room" / "api_metadata.jsonl"

ALLOWED_API_HOSTS = {
    "api.semanticscholar.org",   # citation/venue metadata
    "api.archives-ouvertes.fr",  # HAL search API
    "api.hal.science",           # HAL (new host, same API)
    "hf-mirror.com",             # metadata-only probe
}
MAX_API_BYTES = 2 * 1024 * 1024
S2_MAX_PER_RUN = 10
HAL_MAX_ROWS = 10
UA = "YellowPhoenix-ReadingRoom/0.1 (research; mailto:yellowphoenix369@hotmail.com)"
_last_host_ts: dict = {}

S2_FIELDS = "title,venue,year,citationCount,externalIds,openAccessPdf"
HAL_FIELDS = "halId_s,title_s,uri_s,fileMain_s,openAccess_bool,producedDateY_i"


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] harvest-apis: {msg}", flush=True)


def _append_rows(rows):
    if not rows:
        return
    fd = os.open(str(OUT), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        for r in rows:
            os.write(fd, (json.dumps(r, sort_keys=True) + "\n").encode())
        os.fsync(fd)
    finally:
        os.close(fd)


def _sealed(pid: str) -> bool:
    """Sealed-set check BEFORE any network (quarantine law + exam seal)."""
    try:
        if is_quarantined(pid):
            rm.audit("REFUSE_EXAM", pid=pid, reason="quarantined (held-out) — api harvest")
            return True
    except Exception:
        pass
    try:
        if rm.is_exam(pid):
            rm.audit("REFUSE_EXAM", pid=pid, reason="exam paper — api harvest")
            return True
    except Exception:
        pass
    return False


def _gated_get_json(url: str, pid: str = "", api: str = ""):
    """The room's fetch constitution, applied to JSON APIs. Returns
    (payload, reason). Refusals happen BEFORE any socket opens."""
    ok, reason = rm.gate()
    if not ok:
        return None, reason
    if not url.startswith("https://"):
        rm.audit("ERROR", pid=os.getpid(), reason=f"non-https api url refused: {url[:80]}")
        return None, "non-https scheme"
    host = urllib.parse.urlparse(url).netloc
    if host not in ALLOWED_API_HOSTS:
        rm.audit("ERROR", pid=os.getpid(), reason=f"api host not allowlisted: {host}")
        return None, f"host not allowlisted: {host}"
    delay = rm.PER_DOMAIN_DELAY - (time.time() - _last_host_ts.get(host, 0))
    if delay > 0:
        time.sleep(delay)
    _last_host_ts[host] = time.time()
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    try:
        with urllib.request.urlopen(req, timeout=rm.REQUEST_TIMEOUT) as resp:
            body = resp.read(MAX_API_BYTES + 1)
    except urllib.error.HTTPError as e:
        if e.code in (403, 404, 410):
            # Single missing/paywalled record is not an API outage (2026-12-14 fix)
            rm.audit("SKIP_UNAVAILABLE", pid=pid or os.getpid(), reason=f"api {host} HTTP {e.code}")
            return None, f"HTTP {e.code} unavailable"
        rm._record_failure(f"api {host}: {e}")
        rm.audit("ERROR", pid=os.getpid(), reason=f"api fetch {host}: {str(e)[:120]}")
        return None, f"fetch error: {e}"
    except Exception as e:
        rm._record_failure(f"api {host}: {e}")
        rm.audit("ERROR", pid=os.getpid(), reason=f"api fetch {host}: {str(e)[:120]}")
        return None, f"fetch error: {e}"
    if len(body) > MAX_API_BYTES:
        rm._trip_hard(f"oversize api body from {host}")
        return None, "oversize"
    try:
        payload = json.loads(body.decode())
    except Exception as e:
        rm._record_failure(f"api json {host}: {e}")
        rm.audit("ERROR", pid=os.getpid(), reason=f"api json parse {host}: {str(e)[:120]}")
        return None, f"json error: {e}"
    rm._record_success()
    rm.audit("FETCH", pid=pid or os.getpid(), url=url[:160], bytes=len(body), api=api)
    return payload, "ok"


# ---------------- harvesters ----------------

def harvest_semantic_scholar(pids, limit=S2_MAX_PER_RUN):
    """Citation/venue metadata for arXiv pids (bounded, sealed-filtered)."""
    rows, refused, failed = [], 0, 0
    for pid in list(pids)[:limit]:
        if _sealed(pid):
            refused += 1
            continue
        url = (f"https://api.semanticscholar.org/graph/v1/paper/"
               f"ARXIV:{urllib.parse.quote(str(pid))}?fields={S2_FIELDS}")
        payload, why = _gated_get_json(url, pid=str(pid), api="semanticscholar")
        if payload is None:
            failed += 1
            continue
        rows.append({
            "type": "s2_meta", "pid": str(pid),
            "title": (payload.get("title") or "")[:200],
            "venue": payload.get("venue"),
            "year": payload.get("year"),
            "citations": payload.get("citationCount"),
            "oa_pdf": (payload.get("openAccessPdf") or {}).get("url"),
            "fetched_at": rm._now(),
        })
    _append_rows(rows)
    return {"api": "semanticscholar", "rows": len(rows),
            "refused_sealed": refused, "failed": failed}


def harvest_hal(query, rows=5):
    """Open-access fulltext links from HAL (bounded; OA-only rows kept)."""
    rows = max(1, min(int(rows), HAL_MAX_ROWS))
    url = ("https://api.archives-ouvertes.fr/search/?"
           + urllib.parse.urlencode({"q": query, "fl": HAL_FIELDS,
                                     "rows": rows, "wt": "json"}))
    payload, why = _gated_get_json(url, api="hal")
    if payload is None:
        return {"api": "hal", "rows": 0, "error": why}
    out = []
    for doc in (payload.get("response", {}).get("docs") or []):
        if not doc.get("openAccess_bool") or not doc.get("fileMain_s"):
            continue  # OA fulltext links only — the room fetches the rest itself
        out.append({
            "type": "hal_oa",
            "hal_id": doc.get("halId_s"),
            "title": (doc.get("title_s") or [""])[0][:200],
            "oa_url": doc.get("fileMain_s"),
            "uri": doc.get("uri_s"),
            "year": doc.get("producedDateY_i"),
            "query": query[:120],
            "fetched_at": rm._now(),
        })
    _append_rows(out)
    return {"api": "hal", "rows": len(out),
            "docs_seen": len(payload.get("response", {}).get("docs") or [])}


def hf_mirror_probe(limit=3):
    """Metadata-only hf-mirror reachability probe (models index, tiny)."""
    url = ("https://hf-mirror.com/api/models?"
           + urllib.parse.urlencode({"limit": max(1, min(limit, 5)),
                                     "sort": "lastModified"}))
    payload, why = _gated_get_json(url, api="hf-mirror")
    if payload is None:
        return {"api": "hf-mirror", "ok": False, "error": why}
    sample = [m.get("id") for m in payload[:limit] if isinstance(m, dict)]
    _append_rows([{"type": "hf_mirror_probe", "ok": True,
                   "sample": sample, "fetched_at": rm._now()}])
    return {"api": "hf-mirror", "ok": True, "sample": sample}


# ---------------- verify ----------------

def verify():
    report = {}
    ok, reason = rm.gate()
    say(f"gate: ok={ok} {reason}")
    if not ok:
        return 1

    # 1) SemanticScholar — one live call on a real shelved (non-exam) pid
    fp_dir = REPO_ROOT / "data" / "reading_room" / "fingerprints"
    pid = sorted(p.stem for p in fp_dir.glob("*.json"))[0] if fp_dir.exists() else None
    if pid:
        r = harvest_semantic_scholar([pid], limit=1)
        report["semanticscholar"] = r
        say(f"S2 live call on {pid}: {r}")

    # 2) HAL — one live bounded query
    r = harvest_hal("retrieval augmented generation", rows=2)
    report["hal"] = r
    say(f"HAL live query: {r}")

    # 3) hf-mirror — metadata probe
    r = hf_mirror_probe(limit=2)
    report["hf-mirror"] = r
    say(f"hf-mirror probe: {r}")

    # 4) quarantine filter demo — a REAL quarantined pid, refused pre-network
    qpid = None
    try:
        with open(REPO_ROOT / "data" / "quarantine_pids.jsonl") as f:
            qpid = json.loads(f.readline())["pid"]
    except Exception as e:
        say(f"quarantine demo skipped: {e}")
    if qpid:
        r = harvest_semantic_scholar([qpid], limit=1)
        report["quarantine_demo"] = {"pid": qpid, **r}
        say(f"quarantine demo: pid {qpid} -> {r} (0 rows = refused before any socket)")

    # 5) allowlist demo — a non-allowlisted host refused pre-network
    payload, why = _gated_get_json("https://evil.example.com/steal", api="demo")
    report["allowlist_demo"] = {"refused": payload is None, "reason": why}
    say(f"allowlist demo: {why}")

    rm.audit("TEST", reason="mastery-2 verify", **{k: str(v)[:80] for k, v in report.items()})
    print(json.dumps(report, indent=1))
    return 0


def main():
    if "--verify" in sys.argv:
        return verify()
    print(__doc__)
    return 0


if __name__ == "__main__":
    sys.exit(main())
