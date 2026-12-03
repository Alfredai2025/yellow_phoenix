#!/usr/bin/env python3
"""Bulk corpus fingerprint pass (mastery-1, 2026-12-03).

User word: "que them behind today's fluid work" — the cheap mastery layer:
one fingerprint per paper over the whole arXiv corpus, SAME shape as the
reading room's shelf fingerprints, at corpus scale.

WHAT IS REUSED (inventory law — nothing re-invented):
- Encoder: yp_bridge.MiniLMITQHasher with data/itq_model_512_fixed.npz —
  the exact model+projection closed_loop_reading_room.encode_shelf_text
  uses. Batched here for throughput with BIT-IDENTICAL math
  ((emb - mean) @ proj -> bits = x > 0); --selftest proves equality with
  the single-text path at every service start and aborts loudly on drift.
- Record shape: {"pid", "sha256", "dim", "vec"} — the shelf fingerprint
  record, verbatim.
- Sealed-set law: rows in enforce_quarantine (held-out set) or the room's
  exam set (closed_loop_reading_room.is_exam) are NEVER embedded — skipped
  and counted.

WHY A SIBLING STORE: the shelf keeps one JSON per pid
(data/reading_room/fingerprints/) — right at shelf scale (17 files), wrong
at 1.29M (inode pressure, no indexed lookup, dir thrash); knowledge_graph
.json is an entity graph, not a vector store. Corpus fingerprints
therefore live in a sibling SQLite store
data/reading_room/corpus_fingerprints.db (one file, PK lookups, WAL) —
the shelf's per-file store stays untouched, and shelf pids can be joined
by pid.

FLUID CITIZENSHIP (nice-19 batch organ):
- pauses when load1 > YP_CORPUSFP_LOAD_CAP (default 10);
- pauses when the wrap2 SCORING WINDOW is open (wrap2-orch active AND
  yp-autopoiesis stopped — the fluid-4 signal; build phase runs normally);
- pauses while the reading room's STOP file exists;
- resumable: cursor (last rowid) + counters in
  data/reading_room/corpus_fp_state.json — also the progress line the
  portal/report reads;
- idempotent: INSERT OR IGNORE keyed on pid; a crash loses at most one
  uncommitted batch.

Modes: --run (default; the service mode, walks the whole corpus),
--selftest (encoder equality check only), --spotcheck N (recompute N
stored fingerprints single-text and compare), --status (print state).
"""
import json
import os
import signal
import sqlite3
import subprocess
import sys
import time
from collections import deque
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

CORPUS_DB = REPO_ROOT / "data" / "papers_arxiv_1m.db"
STORE_DB = REPO_ROOT / "data" / "reading_room" / "corpus_fingerprints.db"
STATE = REPO_ROOT / "data" / "reading_room" / "corpus_fp_state.json"
ITQ_PATH = "data/itq_model_512_fixed.npz"  # the shelf's own model file

BATCH_ROWS = int(os.environ.get("YP_CORPUSFP_BATCH_ROWS", "256"))
ENCODE_BATCH = int(os.environ.get("YP_CORPUSFP_ENCODE_BATCH", "64"))
LOAD_CAP = float(os.environ.get("YP_CORPUSFP_LOAD_CAP", "10"))
PAUSE_POLL = int(os.environ.get("YP_CORPUSFP_PAUSE_POLL_S", "60"))
TORCH_THREADS = int(os.environ.get("YP_CORPUSFP_TORCH_THREADS", "4"))
MIN_TEXT_CHARS = 20

_stop = {"flag": False}


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] corpus-fp: {msg}", flush=True)


def _sigterm(_sig, _frm):
    _stop["flag"] = True  # finish the batch, save state, exit clean


# ---------------- guards (fluid-4 semantics) ----------------

def _load1():
    try:
        return os.getloadavg()[0]
    except Exception:
        return 0.0


def _scoring_window_open():
    """wrap2 scoring window = orch armed AND organism stopped (fluid-4).
    Probe failure fails CLOSED (pause) — quiet is safe for a batch organ."""
    try:
        r = subprocess.run(["systemctl", "is-active", "wrap2-orch"],
                           capture_output=True, text=True, timeout=10)
        if (r.stdout or "").strip() not in ("active", "activating", "reloading"):
            return False
        r2 = subprocess.run(["systemctl", "is-active", "yp-autopoiesis"],
                            capture_output=True, text=True, timeout=10)
        return (r2.stdout or "").strip() not in ("active", "activating")
    except Exception:
        return True


def _room_stop():
    return (REPO_ROOT / "data" / "reading_room" / "STOP").exists()


def _pause_reason():
    if _stop["flag"]:
        return "SIGTERM"
    if _room_stop():
        return "reading-room STOP file"
    if _scoring_window_open():
        return "wrap2 scoring window open"
    load = _load1()
    if load > LOAD_CAP:
        return f"load1={load:.1f} > {LOAD_CAP}"
    return None


# ---------------- store ----------------

def _store():
    con = sqlite3.connect(str(STORE_DB), timeout=60)
    con.execute("PRAGMA journal_mode=WAL")
    con.execute("CREATE TABLE IF NOT EXISTS fingerprints("
                " pid TEXT PRIMARY KEY, sha256 TEXT NOT NULL,"
                " dim INTEGER NOT NULL, vec TEXT NOT NULL, fp_at TEXT NOT NULL)")
    con.execute("CREATE INDEX IF NOT EXISTS idx_fp_at ON fingerprints(fp_at)")
    return con


def _load_state():
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def _save_state(st):
    st["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    tmp = STATE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1, sort_keys=True))
    os.replace(tmp, STATE)


# ---------------- encoder (bit-identical batched shelf math) ----------------

class CorpusHasher:
    """MiniLMITQHasher with a batched encode path — SAME model, SAME
    mean/proj, SAME formula ((emb - mean) @ proj > 0), applied row-wise.
    --selftest proves bit-equality with the single-text path."""

    def __init__(self):
        import numpy as np  # noqa: F401 — fail early if missing
        import torch
        torch.set_num_threads(TORCH_THREADS)
        from yp_bridge import MiniLMITQHasher
        self._h = MiniLMITQHasher(itq_path=ITQ_PATH)
        self._h._load()

    def encode_batch(self, texts):
        import numpy as np
        embs = self._h._model.encode(list(texts), convert_to_numpy=True,
                                     batch_size=ENCODE_BATCH,
                                     show_progress_bar=False).astype(np.float32)
        if embs.ndim == 1:
            embs = embs.reshape(1, -1)
        x = (embs - self._h._mean) @ self._h._proj
        return (x > 0).astype(np.uint8)

    def encode_single(self, text):
        return self._h.encode(text)


def _rec_for(pid, text, bits):
    import hashlib
    v = [round(float(b), 6) for b in bits]  # exact shelf record shape
    return (pid, hashlib.sha256(text.encode()).hexdigest(), len(v),
            json.dumps(v), time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


# ---------------- sealed sets (never embedded) ----------------

def _sealed_sets():
    quarantine = set()
    try:
        from enforce_quarantine import _load as _qload
        quarantine = set(_qload())
    except Exception as e:
        say(f"WARNING: quarantine list unreadable ({e}) — refusing to run unsealed")
        raise
    exam = set()
    try:
        import closed_loop_reading_room as rm
        exam = set(rm.load_exam_ids())
    except Exception as e:
        say(f"WARNING: exam set unreadable ({e}) — refusing to run unsealed")
        raise
    return quarantine | exam


# ---------------- modes ----------------

def selftest(hasher=None):
    hasher = hasher or CorpusHasher()
    con = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)
    rows = con.execute("SELECT id, title, abstract FROM papers "
                       "WHERE abstract IS NOT NULL AND length(abstract) > 300 "
                       "ORDER BY rowid LIMIT 3").fetchall()
    con.close()
    texts = [(r[1] or "") + "\n" + (r[2] or "") for r in rows]
    batch = hasher.encode_batch(texts)
    import numpy as np
    for i, t in enumerate(texts):
        single = hasher.encode_single(t)
        if not np.array_equal(single, batch[i]):
            say(f"SELFTEST FAILED on row {i}: batched != single-text encoding")
            return False
    say(f"selftest OK — batched encoding bit-identical to shelf path on {len(texts)} texts")
    return True


def run():
    import numpy as np  # noqa: F401
    hasher = CorpusHasher()
    if not selftest(hasher):
        return 2
    sealed = _sealed_sets()
    say(f"sealed sets loaded: {len(sealed)} ids never embedded")

    st = _load_state()
    st.setdefault("last_rowid", 0)
    st.setdefault("done", 0)
    st.setdefault("skipped_sealed", 0)
    st.setdefault("skipped_empty", 0)
    st.setdefault("started_at", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    st["pid"] = os.getpid()
    st["state"] = "running"

    src = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)
    total = src.execute("SELECT MAX(rowid) FROM papers").fetchone()[0] or 0
    st["total_rowid"] = total
    dst = _store()

    work = deque()  # (ts, done) rolling rate window
    say(f"resuming at rowid {st['last_rowid']} / {total} (done={st['done']})")
    while not _stop["flag"]:
        reason = _pause_reason()
        if reason:
            st["state"] = f"paused: {reason}"
            _save_state(st)
            if reason == "SIGTERM":
                break
            time.sleep(PAUSE_POLL)
            continue
        st["state"] = "running"
        rows = src.execute(
            "SELECT rowid, id, title, abstract FROM papers "
            "WHERE rowid > ? ORDER BY rowid LIMIT ?",
            (st["last_rowid"], BATCH_ROWS)).fetchall()
        if not rows:
            st["state"] = "complete"
            _save_state(st)
            say(f"CORPUS COMPLETE — {st['done']} fingerprints "
                f"({st['skipped_sealed']} sealed, {st['skipped_empty']} empty skipped)")
            return 0
        texts, metas = [], []
        for rowid, pid, title, abstract in rows:
            st["last_rowid"] = rowid
            if pid in sealed:
                st["skipped_sealed"] += 1
                continue
            text = ((title or "") + "\n" + (abstract or "")).strip()
            if len(text) < MIN_TEXT_CHARS:
                st["skipped_empty"] += 1
                continue
            texts.append(text)
            metas.append(pid)
        if texts:
            bits = hasher.encode_batch(texts)
            dst.executemany(
                "INSERT OR IGNORE INTO fingerprints(pid, sha256, dim, vec, fp_at)"
                " VALUES (?,?,?,?,?)",
                [_rec_for(pid, text, bits[i]) for i, (pid, text) in
                 enumerate(zip(metas, texts))])
            dst.commit()
            st["done"] += len(texts)
        now = time.time()
        work.append((now, st["done"]))
        while work and now - work[0][0] > 600:
            work.popleft()
        span = max(1.0, work[-1][0] - work[0][0]) if len(work) > 1 else 1.0
        rate = (work[-1][1] - work[0][1]) / span * 60 if len(work) > 1 else 0.0
        remaining = max(0, total - st["last_rowid"])
        st["rate_per_min"] = round(rate, 1)
        st["eta_hours"] = round(remaining / max(rate, 0.1) / 60, 1) if rate else None
        st["load1"] = round(_load1(), 2)
        _save_state(st)
        if st["done"] and st["done"] % 10000 < BATCH_ROWS:
            say(f"progress: {st['done']} done, {st['rate_per_min']}/min, "
                f"eta {st['eta_hours']}h, cursor {st['last_rowid']}/{total}")
    st["state"] = "stopped (SIGTERM)" if _stop["flag"] else st.get("state")
    _save_state(st)
    say(f"stopped clean at rowid {st['last_rowid']} (done={st['done']})")
    return 0


def spotcheck(n=3):
    hasher = CorpusHasher()
    dst = _store()
    rows = dst.execute("SELECT pid, sha256, vec FROM fingerprints "
                       "ORDER BY RANDOM() LIMIT ?", (n,)).fetchall()
    if not rows:
        say("store empty — nothing to spot-check")
        return 1
    src = sqlite3.connect(f"file:{CORPUS_DB}?mode=ro", uri=True)
    ok = 0
    for pid, sha, vec_json in rows:
        row = src.execute("SELECT title, abstract FROM papers WHERE id=?",
                          (pid,)).fetchone()
        if not row:
            say(f"  ✗ {pid}: not found in corpus?!")
            continue
        text = ((row[0] or "") + "\n" + (row[1] or "")).strip()
        import hashlib
        import numpy as np
        single = hasher.encode_single(text)
        stored = np.array(json.loads(vec_json))
        match_vec = np.array_equal(single.astype(float), stored)
        match_sha = hashlib.sha256(text.encode()).hexdigest() == sha
        ones = int(stored.sum())
        print(f"  {'✓' if (match_vec and match_sha) else '✗'} {pid}: "
              f"title={str(row[0])[:60]!r} vec_match={match_vec} "
              f"sha_match={match_sha} bits_set={ones}/512")
        ok += match_vec and match_sha
    src.close()
    say(f"spotcheck: {ok}/{len(rows)} fingerprints verified against their papers")
    return 0 if ok == len(rows) else 1


def main():
    signal.signal(signal.SIGTERM, _sigterm)
    if "--selftest" in sys.argv:
        return 0 if selftest() else 2
    if "--spotcheck" in sys.argv:
        n = 3
        for a in sys.argv:
            if a.startswith("--spotcheck="):
                n = int(a.split("=", 1)[1])
        return spotcheck(n)
    if "--status" in sys.argv:
        print(json.dumps(_load_state(), indent=1, sort_keys=True))
        return 0
    return run()


if __name__ == "__main__":
    sys.exit(main())
