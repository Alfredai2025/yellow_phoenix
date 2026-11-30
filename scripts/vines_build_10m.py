#!/usr/bin/env python3
"""VINES BUILD @ 5.7M (the "10M" corpus — DB holds 5.65M papers as of 2026-09-28;
scales to 10M if the heart table grows — streams whatever is present).

Two streaming passes over the heart DB, row-aligned EXACTLY with
build_index_10m.py output (data/index_10m_hashes.bin): same rowid ASC order,
same quarantine skip. The i-th record in every output file below corresponds
to the i-th record in the YISM hash file. DO NOT change one without the other.

Pass A (fit): strided sample -> OPQ32 rotation, PQ64 on rotated, PQ64 on raw,
SVD ladders (96 int8 + 16 f16). Reuses itq_model_1m_1024 (same basis-reuse
contract as the 512 model in build_index_10m.py).

Pass B (emit): full sequential stream ->
  embeddings.bin  float32 N x 384 (teacher/gt basis for gate refits; ~8.7GB @5.65M)
  opq64.bin       uint8  N x 64    (OPQ-rotated PQ64)
  pq64.bin        uint8  N x 64    (plain PQ64)
  lad96.bin       int8   N x 96    (int8 PCA ladder)
  f16.bin         f16    N x 16    (float16 micro-ladder)
  hash1024.bin    uint8  N x 128   (1024-bit ITQ hashes, dual-hash gate feature)

Resumable via data/vines_10m/build_state.json; self-pauses on lid close
(same contract as build_index_10m.py). Re-run to resume.

Run AFTER build_index_10m.py completes (CPU/MiniLM contention), with the
encode's state file present so the row-alignment cap is exact.
"""
import json
import os

# OpenMP runtime conflict fix (2026-09-29): faiss's libomp segfaults in parallel
# regions when torch/SentenceTransformer initialized its threads first (crash
# report: SIGSEGV in __kmp_suspend_initialize_thread). Import faiss FIRST and
# pin thread counts before numpy/torch come up.
os.environ.setdefault("OMP_NUM_THREADS", "12")  # 12-core Mac: 4749 vs 1964 docs/s at 8
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
import faiss  # noqa: F401,E402  (must precede sentence_transformers import)

import sqlite3
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lid_gate import lid_closed

BASE = Path(__file__).resolve().parent.parent
HEART = BASE / "data" / "phoenix_arxiv_1m.db"
OUT = BASE / "data" / "vines_10m"
OUT.mkdir(exist_ok=True)
ENCODE_STATE = BASE / "data" / "index_10m_build_state.json"
STATE = OUT / "build_state.json"
BATCH = 5000
D = 384
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.0f}s]", *a, flush=True)

os.chdir(BASE)
from scripts.enforce_quarantine import is_quarantined  # noqa: E402

ENC_MAX_ROWID = json.load(open(ENCODE_STATE))["last_rowid"] if ENCODE_STATE.exists() else None
if ENC_MAX_ROWID is None:
    sys.exit("encode state not found — run build_index_10m.py first (row alignment).")
log(f"row-alignment cap: encode last_rowid = {ENC_MAX_ROWID:,}")

db = sqlite3.connect(f"file:{HEART}?mode=ro", uri=True)
total = db.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
log(f"heart: {total:,} papers (encode saw {ENC_MAX_ROWID:,})")

from sentence_transformers import SentenceTransformer  # noqa: E402
model = SentenceTransformer(str(BASE / "models" / "all-MiniLM-L6-v2"), local_files_only=True)

# ---------------- Pass A: fit on strided sample ----------------
SAMPLE_STRIDE = 20
SAMPLE_CAP = 120_000
fit_p = OUT / "vines_fit.npz"
if fit_p.exists():
    z = np.load(fit_p)
    log(f"fit artifacts present (skipping Pass A): {list(z.files)}")
else:
    log(f"Pass A: fitting on strided sample (1/{SAMPLE_STRIDE}, cap {SAMPLE_CAP:,})")
    rows = db.execute(
        "SELECT title, abstract FROM papers WHERE rowid % ? = 3 AND rowid <= ? "
        "ORDER BY rowid LIMIT ?", (SAMPLE_STRIDE, ENC_MAX_ROWID, SAMPLE_CAP)).fetchall()
    log(f"sample rows: {len(rows):,} — encoding")
    texts = [(t or "") + " " + (a or "") for t, a in rows]
    S = np.empty((len(texts), D), dtype=np.float32)
    for i in range(0, len(texts), 1024):
        S[i:i+1024] = model.encode(texts[i:i+1024], convert_to_numpy=True,
                                   show_progress_bar=False, batch_size=256)
    mean = S.mean(0)
    Sc = S - mean
    log("fitting OPQ32 rotation")
    rot = faiss.OPQMatrix(D, 32); rot.train(np.ascontiguousarray(S))
    log("OPQ32 rotation fitted")
    rotA = faiss.vector_to_array(rot.A).reshape(D, D).astype(np.float32)
    rotb = faiss.vector_to_array(rot.b).astype(np.float32) if rot.b.size() else np.zeros(D, np.float32)
    Y = rot.apply_py(np.ascontiguousarray(S)).astype(np.float32)
    log("fitting PQ64 (rotated + plain)")
    o64 = faiss.ProductQuantizer(D, 64, 8); o64.train(np.ascontiguousarray(Y))
    log("PQ64 rotated fitted")
    p64 = faiss.ProductQuantizer(D, 64, 8); p64.train(np.ascontiguousarray(S))
    log("PQ64 plain fitted")
    U, Sv, Vt = np.linalg.svd(Sc[:60_000], full_matrices=False)
    log("SVD ladders fitted")
    P96 = Vt[:96].T.astype(np.float32)
    lp = Sc @ P96
    lscale = lp.std(0, keepdims=True) + 1e-6
    P16 = Vt[:16].T.astype(np.float32)
    np.savez(fit_p, P96=P96, lscale=lscale.astype(np.float32), P16=P16, mean=mean.astype(np.float32),
             opq_centroids=faiss.vector_to_array(o64.centroids), pq_centroids=faiss.vector_to_array(p64.centroids),
             rotA=rotA, rotb=rotb, n_sample=len(S))
    log(f"fit saved -> {fit_p}")

z = np.load(fit_p)
mean = z["mean"].astype(np.float32); rotA = z["rotA"]; rotb = z["rotb"]
P96 = z["P96"]; lscale = z["lscale"]; P16 = z["P16"]
oC = z["opq_centroids"].reshape(64, 256, 6)
pC = z["pq_centroids"].reshape(64, 256, 6)

m1024 = np.load(BASE / "data" / "itq_model_1m_1024.npz")
proj1024 = (m1024["W"].astype(np.float32) @ m1024["R"].astype(np.float32))
mean1024 = m1024["mean"].astype(np.float32)

# ---------------- Pass B: full sequential emit ----------------
FILES = {"embeddings.bin": np.dtype(np.float32), "opq64.bin": np.dtype(np.uint8),
         "pq64.bin": np.dtype(np.uint8), "lad96.bin": np.dtype(np.int8),
         "f16.bin": np.dtype(np.float16), "hash1024.bin": np.dtype(np.uint8)}
SHAPE_TAIL = {"embeddings.bin": D, "opq64.bin": 64, "pq64.bin": 64,
              "lad96.bin": 96, "f16.bin": 16, "hash1024.bin": 128}

state = json.load(open(STATE)) if STATE.exists() else {"last_rowid": 0, "emitted": 0}
log(f"Pass B: resume from rowid {state['last_rowid']:,}, {state['emitted']:,} emitted")
fresh = state["last_rowid"] == 0
if fresh:
    state = {"last_rowid": 0, "emitted": 0}

handles = {name: open(OUT / name, "ab" if not fresh else "wb") for name in FILES}

last = state["last_rowid"]; emitted = state["emitted"]
try:
    while True:
        rows = db.execute(
            "SELECT rowid, title, abstract FROM papers WHERE rowid > ? AND rowid <= ? "
            "ORDER BY rowid LIMIT ?", (last, ENC_MAX_ROWID, BATCH)).fetchall()
        if not rows:
            break
        texts, kept = [], []
        for rowid, t, a in rows:
            last = rowid
            # quarantine must be checked against pid like build_index_10m;
            # pid filter happens below via is_quarantined on the pid column
            texts.append((t or "") + " " + (a or ""))
            kept.append(rowid)
        # re-fetch pids for quarantine (cheap, same rows)
        pids = {r[0]: r[1] for r in db.execute(
            f"SELECT rowid, id FROM papers WHERE rowid BETWEEN ? AND ?",
            (kept[0], kept[-1])).fetchall()}
        texts = [tx for tx, rid in zip(texts, kept) if not is_quarantined(pids[rid])]
        skipped = len(kept) - len(texts)
        E = np.empty((len(texts), D), dtype=np.float32)
        for i in range(0, len(texts), 1024):
            E[i:i+1024] = model.encode(texts[i:i+1024], convert_to_numpy=True,
                                       show_progress_bar=False, batch_size=256)
        Ec = E - mean
        Y = (E @ rotA.T + rotb).astype(np.float32)
        # Fast path (2026-09-29): FAISS C++ compute_codes — ~25x faster than the
        # chunked-numpy loop it replaced, identical exact-L2 argmin semantics.
        # The PQ objects were built from z-fit artifacts, so rebuild lightweight
        # wrappers here rather than retraining.
        if not globals().get("_pq_fast"):
            o64f = faiss.ProductQuantizer(D, 64, 8)
            faiss.copy_array_to_vector(oC.reshape(-1), o64f.centroids)
            p64f = faiss.ProductQuantizer(D, 64, 8)
            faiss.copy_array_to_vector(pC.reshape(-1), p64f.centroids)
            globals()["_pq_fast"] = (o64f, p64f)
        o64f, p64f = globals()["_pq_fast"]
        oc = o64f.compute_codes(np.ascontiguousarray(Y)).astype(np.uint8)
        pc = p64f.compute_codes(np.ascontiguousarray(E)).astype(np.uint8)
        lz = np.clip(np.round((Ec @ P96) / lscale), -3, 3).astype(np.int8)
        f16 = (Ec @ P16).astype(np.float16)
        H1024 = np.packbits(((E - mean1024) @ proj1024 >= 0), axis=1)
        chunks = {"embeddings.bin": E, "opq64.bin": oc, "pq64.bin": pc,
                  "lad96.bin": lz, "f16.bin": f16, "hash1024.bin": H1024}
        for name, arr in chunks.items():
            arr.astype(FILES[name], copy=False).tofile(handles[name])
        emitted += len(texts)
        state = {"last_rowid": last, "emitted": emitted}
        json.dump(state, open(STATE, "w"))
        if lid_closed():
            log("LID CLOSED — pausing (resume: re-run, state saved)")
            break
        log(f"rowid {last:,} | emitted {emitted:,} | quarantined {skipped}")
finally:
    for h in handles.values():
        h.close()

cfg = {"K": 200, "seed": 31337, "n_docs": emitted, "dim": D,
       "files": {k: int(SHAPE_TAIL[k]) for k in FILES},
       "aligns_with": "data/index_10m_hashes.bin (i-th record == i-th YISM entry)",
       "cap_rowid": ENC_MAX_ROWID}
json.dump(cfg, open(OUT / "config.json", "w"), indent=1)
log("VINES 10M BUILD COMPLETE ->", OUT)
log("sizes:", {f: os.path.getsize(OUT / f) for f in FILES})
