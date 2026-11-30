#!/usr/bin/env python3
"""
MiniLM embedding pipeline for Yellow Phoenix.

Uses the local all-MiniLM-L6-v2 model (384-dim) and stores embeddings as
raw float32 bytes in papers.embedding_blob — the column actually read by
yp_semantic_search.py and yp_fast_rerank.py.

Resumable: skips rows where embedding_blob IS NOT NULL.
"""

import json
import logging
import os
import sqlite3
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

DB_PATH = Path.home() / "yellow_phoenix" / "crystal_mind.db"
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "all-MiniLM-L6-v2"
BATCH_SIZE = 64
TEXT_LIMIT = 4000
LOG_DIR = Path.home() / "alfred-v2" / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [MINILM_EMBED] %(levelname)s: %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "minilm_embedding_pipeline.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("phoenix.minilm_embedding_pipeline")


def get_pending_rows(limit: Optional[int] = None) -> List[Tuple[str, str, Optional[str], Optional[str]]]:
    """Return (id, title, abstract, full_text) rows needing embeddings."""
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    try:
        cur = conn.cursor()
        sql = """
            SELECT id, title, abstract, full_text
            FROM papers
            WHERE embedding_blob IS NULL
            ORDER BY id
        """
        params = ()
        if limit:
            sql += " LIMIT ?"
            params = (limit,)
        cur.execute(sql, params)
        return cur.fetchall()
    finally:
        conn.close()


def choose_text(title: str, abstract: Optional[str], full_text: Optional[str]) -> str:
    if full_text:
        return full_text[:TEXT_LIMIT]
    if abstract:
        return abstract[:TEXT_LIMIT]
    return title or ""


def load_model():
    logger.info(f"Loading MiniLM model from {MODEL_PATH} ...")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        logger.error("sentence_transformers not installed. Run: pip install sentence-transformers")
        raise
    model = SentenceTransformer(str(MODEL_PATH))
    logger.info(f"Model loaded. Output dim: {model.get_sentence_embedding_dimension()}")
    return model


def process_all(batch_size: int = BATCH_SIZE):
    model = load_model()
    rows = get_pending_rows()
    total = len(rows)
    logger.info(f"Pending rows for embedding: {total}")
    if not rows:
        return {"processed": 0, "failed": 0, "total": 0}

    processed = 0
    failed = 0
    conn = sqlite3.connect(str(DB_PATH), timeout=30.0)
    try:
        cur = conn.cursor()
        for i in range(0, total, batch_size):
            batch = rows[i : i + batch_size]
            texts = [choose_text(title, abstract, full_text) for (_id, title, abstract, full_text) in batch]
            ids = [r[0] for r in batch]

            # Encode
            t0 = time.time()
            try:
                embs = model.encode(
                    texts,
                    batch_size=len(batch),
                    show_progress_bar=False,
                    convert_to_numpy=True,
                    normalize_embeddings=False,
                )
            except Exception as e:
                logger.error(f"Encoding batch {i}-{i+len(batch)} failed: {e}")
                failed += len(batch)
                continue
            encode_ms = (time.time() - t0) * 1000

            # Store float32 bytes
            for pid, emb in zip(ids, embs):
                try:
                    blob = np.asarray(emb, dtype=np.float32).tobytes()
                    cur.execute(
                        """UPDATE papers
                           SET embedding_blob = ?,
                               embedding_generated = 1,
                               pipeline_stage = 'embedded'
                           WHERE id = ?""",
                        (blob, pid),
                    )
                except Exception as e:
                    logger.warning(f"Failed to store embedding for {pid}: {e}")
                    failed += 1
                    continue
                processed += 1

            conn.commit()
            logger.info(
                f"Batch {i//batch_size + 1}/{(total-1)//batch_size + 1} | "
                f"processed={processed}/{total} failed={failed} encode_time={encode_ms:.0f}ms"
            )
    finally:
        conn.close()

    return {"processed": processed, "failed": failed, "total": total}


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate MiniLM embeddings for papers")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="Encoding batch size")
    parser.add_argument("--limit", type=int, default=None, help="Process at most N rows")
    args = parser.parse_args()

    t0 = time.time()
    result = process_all(batch_size=args.batch_size)
    elapsed = time.time() - t0
    result["elapsed_seconds"] = elapsed
    logger.info(f"DONE in {elapsed/60:.1f}m: {result}")

    report_path = Path.home() / "alfred-v2" / "phoenix_data" / "minilm_embedding_report.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(result, f, indent=2, default=str)
    print(json.dumps(result, indent=2, default=str))
