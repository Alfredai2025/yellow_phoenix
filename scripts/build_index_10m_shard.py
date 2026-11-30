#!/usr/bin/env python3
"""Sharded 10M index builder — one rowid range per process.

Identical hashing/packing to build_index_10m.py (same ITQ-512 space, same
text rule, same quarantine gate, same YISM v1 layout). Each shard writes its
own YISM file + state file and resumes where it left off, so the orchestrator
can re-run completed shards as no-ops. Merge step concatenates payloads in
shard order => global ascending-rowid order, byte-identical to a sequential
build.

Usage: build_index_10m_shard.py --start 1 --end 1418259 \
          --out data/index_10m_shard_0.bin --state data/index_10m_shard_0_state.json
"""
import argparse
import json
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
QUARANTINE = BASE / "data" / "quarantine_pids.jsonl"
BATCH = 5000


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
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, required=True)   # first rowid (inclusive)
    ap.add_argument("--end", type=int, required=True)     # last rowid (inclusive)
    ap.add_argument("--out", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--device", default=None,
                    help="e.g. 'cpu' — MPS/GPU inference inflates kernel wired "
                         "memory to ~13GB (measured); CPU keeps it pageable")
    a = ap.parse_args()

    out_path = Path(a.out)
    if not out_path.is_absolute():
        out_path = BASE / out_path
    state_path = Path(a.state)
    if not state_path.is_absolute():
        state_path = BASE / state_path

    from scripts.enforce_quarantine import is_quarantined

    d = np.load(BASE / "data" / "itq_model_1m_512.npz")
    mean = d["mean"] if "mean" in d else d["m"]
    proj = d["W"] @ d["R"] if ("W" in d and "R" in d) else d.get("proj", d.get("R"))

    state = {"last_rowid": a.start - 1, "hashed": 0}
    if state_path.exists():
        state = json.load(open(state_path))

    # integrity repair: state can claim completion while the file is short
    # (observed 2026-10-02: both shards missing their tail rows after exit).
    # Truncate to whole records, rewind state to the last on-disk rowid, and
    # let the normal loop re-encode the missing tail deterministically.
    if out_path.exists():
        size = out_path.stat().st_size
        if size >= 14:
            body = size - 14
            whole = body // 72
            with open(out_path, "r+b") as f:
                f.truncate(14 + whole * 72)
            if whole > 0:
                with open(out_path, "rb") as f:
                    f.seek(14 + (whole - 1) * 72)
                    r_disk = struct.unpack("<Q", f.read(8))[0]
            else:
                r_disk = a.start - 1
            if state["last_rowid"] >= a.end and state["hashed"] > whole:
                print(f"REPAIR: state says {state['hashed']} but file has {whole} "
                      f"rows — re-encoding tail from rowid {r_disk}", flush=True)
                state = {"last_rowid": r_disk, "hashed": whole}

    print(f"shard [{a.start},{a.end}] resume from rowid {state['last_rowid']}, "
          f"{state['hashed']} hashed", flush=True)

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(BASE / "models" / "all-MiniLM-L6-v2"),
                                local_files_only=True, device=a.device)

    db = sqlite3.connect(f"file:{HEART}?mode=ro", uri=True)

    # fresh output only if this shard never wrote (resume appends)
    if state["last_rowid"] == a.start - 1 and not out_path.exists():
        with open(out_path, "wb") as f:
            f.write(b"YISM" + bytes([1]) + struct.pack("<Q", 0) + bytes([64]))

    t0 = time.time()
    last = state["last_rowid"]
    hashed = state["hashed"]
    skipped_q = 0

    with open(out_path, "ab") as out:
        while True:
            rows = db.execute(
                "SELECT rowid, id, title, abstract FROM papers "
                "WHERE rowid > ? AND rowid <= ? ORDER BY rowid LIMIT ?",
                (last, a.end, BATCH)).fetchall()
            if not rows:
                break
            ids, texts = [], []
            for rowid, pid, title, abstract in rows:
                last = rowid
                if is_quarantined(pid):
                    skipped_q += 1
                    continue
                t = (title or "").strip()
                ab = (abstract or "").strip()
                text = f"{t}. {ab}"[:512] if ab else t
                if not text:
                    continue
                ids.append((rowid, pid))
                texts.append(text)
            if texts:
                hashes = itq_hash(texts, model, proj, mean)
                for (rowid, pid), h in zip(ids, hashes):
                    out.write(struct.pack("<Q", rowid) + h.tobytes())
                hashed += len(ids)
            out.flush()  # never let state get ahead of the file (kill-safe)
            state = {"last_rowid": last, "hashed": hashed}
            json.dump(state, open(state_path, "w"))
            if lid_closed():
                print("LID CLOSED — pausing encode (resume: re-run, state saved)",
                      flush=True)
                break  # clean exit; state file is current
            el = time.time() - t0
            rate = hashed / el if el > 0 else 0
            print(f"  shard[{a.start}-{a.end}] rowid {last:,} | hashed {hashed:,} | "
                  f"q {skipped_q} | {rate:,.0f}/s | {el:.0f}s", flush=True)

    # finalize header count for this shard
    with open(out_path, "r+b") as f:
        f.seek(5)
        f.write(struct.pack("<Q", hashed))
    db.close()
    done = last >= a.end
    print(f"shard [{a.start},{a.end}] {'DONE' if done else 'INCOMPLETE'}: "
          f"{hashed:,} hashes ({skipped_q} quarantined), "
          f"{time.time()-t0:.0f}s -> {out_path}", flush=True)
    sys.exit(0 if done else 2)


if __name__ == "__main__":
    main()
