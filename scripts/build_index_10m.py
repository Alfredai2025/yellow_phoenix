#!/usr/bin/env python3
"""10M index builder — Pass A: stream-encode heart rows to a YISM hash file.

Incremental and re-runnable: tracks last-hashed rowid in
data/index_10m_build_state.json and resumes. Python never holds float
embeddings — each 5k batch is encoded and freed.

Output format (YISM v1, matching src/ism_flat.rs):
  4B magic "YISM" + 1B version + 8B count LE + 1B hash_len(=64)
  + count × (8B id LE + 64B hash)

Quarantine gate: quarantined pids (held-out exam set) are skipped —
the exam set never enters the index.
"""
import json
import os
import sqlite3
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lid_gate import lid_closed

BASE = Path(__file__).resolve().parent.parent
HEART = BASE / "data" / "phoenix_arxiv_1m.db"
OUT = BASE / "data" / "index_10m_hashes.bin"
STATE = BASE / "data" / "index_10m_build_state.json"
QUARANTINE = BASE / "data" / "quarantine_pids.jsonl"
BATCH = 5000
HEADER_LEN = 14


def load_quarantine():
    q = set()
    if QUARANTINE.exists():
        for line in open(QUARANTINE):
            try:
                q.add(json.loads(line)["pid"])
            except Exception:
                pass
    return q


def itq_hash(texts, model, proj, mean):
    """MiniLM + ITQ-512 per batch. (emb - mean) @ proj > 0 -> packbits."""
    embs = model.encode(texts, convert_to_numpy=True,
                        show_progress_bar=False, batch_size=256)
    V = (embs.astype(np.float64) - mean) @ proj
    return np.packbits((V > 0).astype(np.uint8), axis=1)


def main():
    sys.path.insert(0, str(BASE))
    from scripts.enforce_quarantine import is_quarantined

    d = np.load(BASE / "data" / "itq_model_1m_512.npz")
    mean = d["mean"] if "mean" in d else d["m"]
    proj = d["W"] @ d["R"] if ("W" in d and "R" in d) else d.get("proj", d.get("R"))

    state = {"last_rowid": 0, "hashed": 0}
    if STATE.exists():
        state = json.load(open(STATE))
    print(f"resume from rowid {state['last_rowid']}, {state['hashed']} hashed")

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(BASE / "models" / "all-MiniLM-L6-v2"),
                                local_files_only=True)

    db = sqlite3.connect(f"file:{HEART}?mode=ro", uri=True)
    total = db.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
    print(f"heart: {total:,} papers")

    # init output file with YISM header if fresh
    fresh = not OUT.exists() or state["last_rowid"] == 0
    if fresh:
        with open(OUT, "wb") as f:
            f.write(b"YISM" + bytes([1]) + struct.pack("<Q", 0) + bytes([64]))
        state = {"last_rowid": 0, "hashed": 0}

    t0 = time.time()
    last = state["last_rowid"]
    hashed = state["hashed"]
    skipped_q = 0

    with open(OUT, "ab") as out:
        while True:
            rows = db.execute(
                "SELECT rowid, id, title, abstract FROM papers "
                "WHERE rowid > ? ORDER BY rowid LIMIT ?",
                (last, BATCH)).fetchall()
            if not rows:
                break
            ids, texts = [], []
            for rowid, pid, title, abstract in rows:
                last = rowid
                if is_quarantined(pid):
                    skipped_q += 1
                    continue
                t = (title or "").strip()
                a = (abstract or "").strip()
                text = f"{t}. {a}"[:512] if a else t
                if not text:
                    continue
                ids.append((rowid, pid))
                texts.append(text)
            if texts:
                hashes = itq_hash(texts, model, proj, mean)
                for (rowid, pid), h in zip(ids, hashes):
                    out.write(struct.pack("<Q", rowid) + h.tobytes())
                hashed += len(ids)
            state = {"last_rowid": last, "hashed": hashed}
            json.dump(state, open(STATE, "w"))
            if lid_closed():
                print("LID CLOSED — pausing encode (resume: re-run, state saved)",
                      flush=True)
                break  # clean exit; index_10m_build_state.json is current
            el = time.time() - t0
            rate = hashed / el if el > 0 else 0
            print(f"  rowid {last:,} | hashed {hashed:,} | quarantined {skipped_q} | "
                  f"{rate:,.0f}/s | {el:.0f}s", flush=True)

    # finalize header count
    with open(OUT, "r+b") as f:
        f.seek(5)
        f.write(struct.pack("<Q", hashed))
    db.close()
    print(f"DONE: {hashed:,} hashes written ({skipped_q} quarantined skipped), "
          f"{time.time()-t0:.0f}s total → {OUT}")


if __name__ == "__main__":
    main()
