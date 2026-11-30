#!/usr/bin/env python3
"""Salvage the two shard files after kill-buffer losses (2026-10-02 incident).

Forensics: three kill events (burst drain + manual pkill) each lost one
stdio-buffer tail (~420-900 rows) AFTER the state file was saved — state got
ahead of the files, leaving middle gaps:
  shard 0: [29121..30000], [39101..40000], [74581..75000]  (880+900+420)
  shard 1: [2974839..2976518], [2980159..2981518]          (1680+1360)
(Shard 0's 12,702-row gap at ~1.27M is the quarantine gate — NOT a loss.)

This script re-encodes exactly those rowids with the identical rule
(title. abstract[:512], quarantine gate, MiniLM ITQ-512), appends, sorts each
shard ascending, and fixes headers + state. Idempotent via a done-marker.
"""
import json
import struct
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
BASE = Path(__file__).resolve().parent.parent
HEART = BASE / "data" / "phoenix_arxiv_1m.db"
import sqlite3

GAPS = {
    0: [(29_121, 30_000), (39_101, 40_000), (74_581, 75_000)],
    1: [(2_974_839, 2_976_518), (2_980_159, 2_981_518)],
}
HEADER = 14
EXPECTED = {0: 2_823_816, 1: 2_836_517}
RANGE_END = {0: 2_836_518, 1: 5_673_035}
DONE = BASE / "data/.shard_salvage_done"


def itq_hash(texts, model, proj, mean):
    embs = model.encode(texts, convert_to_numpy=True,
                        show_progress_bar=False, batch_size=256)
    V = (embs.astype(np.float64) - mean) @ proj
    return np.packbits((V > 0).astype(np.uint8), axis=1)


def main():
    if DONE.exists():
        print("salvage already done — exiting"); return
    from scripts.enforce_quarantine import is_quarantined
    from sentence_transformers import SentenceTransformer

    d = np.load(BASE / "data" / "itq_model_1m_512.npz")
    mean = d["mean"] if "mean" in d else d["m"]
    proj = d["W"] @ d["R"] if ("W" in d and "R" in d) else d.get("proj", d.get("R"))
    model = SentenceTransformer(str(BASE / "models" / "all-MiniLM-L6-v2"),
                                local_files_only=True, device="cpu")
    db = sqlite3.connect(f"file:{HEART}?mode=ro", uri=True)

    for i, gaps in GAPS.items():
        path = BASE / f"data/index_10m_shard_{i}.bin"
        mm = np.memmap(path, dtype=np.uint8, mode="r+")
        n = (len(mm) - HEADER) // 72
        ids = mm[HEADER:].reshape(n, 72)[:, :8].copy().view("<u8").ravel()

        # re-encode the missing rowids
        add_ids, add_texts = [], []
        skipped_q = 0
        for lo, hi in gaps:
            for rowid, pid, t, a in db.execute(
                    "SELECT rowid, id, title, abstract FROM papers "
                    "WHERE rowid >= ? AND rowid <= ? ORDER BY rowid", (lo, hi)):
                if is_quarantined(pid):
                    skipped_q += 1; continue
                t = (t or "").strip(); a = (a or "").strip()
                text = f"{t}. {a}"[:512] if a else t
                if not text:
                    continue
                add_ids.append(rowid); add_texts.append(text)
        print(f"shard {i}: re-encoding {len(add_ids)} rows ({skipped_q} quarantined)", flush=True)
        assert skipped_q == 0, "gap rows unexpectedly quarantined"
        new_rows = b""
        for s in range(0, len(add_texts), 4000):
            e = min(s + 4000, len(add_texts))
            h = itq_hash(add_texts[s:e], model, proj, mean)
            for rid, hh in zip(add_ids[s:e], h):
                new_rows += struct.pack("<Q", rid) + hh.tobytes()

        # append, then sort the whole shard ascending by rowid
        old = np.asarray(mm[HEADER:HEADER + n * 72]).copy()
        extra = np.frombuffer(new_rows, dtype=np.uint8)
        full = np.concatenate([old, extra])
        m2 = full.reshape(-1, 72)
        order = np.argsort(m2[:, :8].copy().view("<u8").ravel(), kind="stable")
        m2 = m2[order]
        final_ids = m2[:, :8].copy().view("<u8").ravel()
        assert len(final_ids) == EXPECTED[i], f"shard {i}: {len(final_ids)} != {EXPECTED[i]}"
        assert np.all(np.diff(final_ids.astype(np.int64)) > 0), f"shard {i} dupes/gaps remain"
        del mm
        # grow the file, then write the sorted body
        with open(path, "r+b") as f:
            f.truncate(HEADER + len(m2) * 72)
        mmw = np.memmap(path, dtype=np.uint8, mode="r+")
        mmw[HEADER:HEADER + len(m2) * 72] = m2.ravel()
        mmw.flush()
        del mmw
        # header + state
        with open(path, "r+b") as f:
            f.seek(5); f.write(struct.pack("<Q", EXPECTED[i]))
        json.dump({"last_rowid": RANGE_END[i], "hashed": EXPECTED[i]},
                  open(BASE / f"data/index_10m_shard_{i}_state.json", "w"))
        print(f"shard {i}: salvaged -> {EXPECTED[i]:,} rows, ascending verified", flush=True)
        del old, extra, full, m2

    db.close()
    DONE.touch()
    print("SALVAGE COMPLETE")


if __name__ == "__main__":
    main()
