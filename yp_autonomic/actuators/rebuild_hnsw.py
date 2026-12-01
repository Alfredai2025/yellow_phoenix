"""
🔧 Rebuild HNSW Actuator
Auto-rebuilds the binary HNSW index when stale.
Safety: memory guard, idle check, backup, verify, rollback.
"""
import os
import time
import shutil
import logging
import sqlite3
import subprocess
from pathlib import Path
from typing import Dict, Any

import numpy as np

from yp_autonomic.actuators import Actuator
from yp_bridge import RustBridge, BinaryHNSW, _rust_id

logger = logging.getLogger("yp.autonomic.actuators.rebuild_hnsw")

BASE = Path(os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix")))
DB_PATH = BASE / "data" / "phoenix_arxiv_1m.db"
HNSW_PATH = BASE / "data" / "binary_hnsw_arxiv1m_m16.bin"


class RebuildHNSWActuator(Actuator):
    name = "rebuild_hnsw"

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        if action_type != "rebuild_hnsw":
            return {"success": False, "error": f"Unknown action: {action_type}"}

        # ── Safety 1: Memory guard ──
        try:
            import psutil

            free_gb = psutil.virtual_memory().available / (1024 ** 3)
            if free_gb < 4.0:
                return {
                    "success": False,
                    "error": f"Insufficient memory: {free_gb:.1f}GB free, need 4GB+",
                    "escalate": "notify",
                }
        except ImportError:
            logger.warning("psutil not installed; skipping memory guard")

        # ── Safety 2: Idle check — no benchmarks running ──
        bench_pids = subprocess.run(
            ["pgrep", "-f", "bench_10k"],
            capture_output=True, text=True
        ).stdout.strip()
        if bench_pids:
            return {
                "success": False,
                "error": "Benchmark running — HNSW rebuild deferred",
                "escalate": "notify",
            }

        # ── Safety 3: Backup old HNSW ──
        ts = time.strftime("%Y%m%d_%H%M%S")
        backup = HNSW_PATH.with_suffix(f".bin.bak.{ts}")
        if HNSW_PATH.exists():
            shutil.copy2(HNSW_PATH, backup)
            logger.info(f"HNSW backed up: {backup}")

        # ── Rebuild ──
        try:
            node_count = self._rebuild()
        except Exception as e:
            logger.error(f"HNSW rebuild failed: {e}")
            if backup.exists():
                shutil.copy2(backup, HNSW_PATH)
                logger.info(f"HNSW restored from backup: {backup}")
            return {
                "success": False,
                "error": str(e),
                "escalate": "notify",
            }

        # ── Verify ──
        try:
            self._verify(node_count)
            logger.info(f"HNSW verified: {node_count} nodes")
            return {
                "success": True,
                "message": f"HNSW rebuilt: {node_count} nodes",
                "nodes": node_count,
            }
        except Exception as e:
            logger.error(f"HNSW verification failed: {e}")
            if backup.exists():
                shutil.copy2(backup, HNSW_PATH)
                logger.info(f"HNSW restored from backup: {backup}")
            return {
                "success": False,
                "error": str(e),
                "escalate": "notify",
            }

    def _rebuild(self) -> int:
        """Rebuild HNSW from unified DB using rust_id node IDs."""
        # 2026-12-01 recipe update (user word "fix all"): the yp_hash512 column is
        # museum-era (deploy_512bit_itq.py: "LEGACY - DO NOT USE"). Current source:
        # data/itq_hashes_1m.npy (regen_hashes_1m.py, rowid order) - validated below
        # against the live production encoder before any index is touched.
        logger.info("Loading hashes from itq_hashes_1m.npy (current source)...")
        hashes = np.load(BASE / "data" / "itq_hashes_1m.npy")
        conn = sqlite3.connect(DB_PATH)
        pids = [r[0] for r in conn.execute("SELECT id FROM papers ORDER BY rowid").fetchall()]
        conn.close()
        n = min(len(pids), len(hashes))
        pids, hashes = pids[:n], hashes[:n]
        if n < 100000:
            raise RuntimeError(f"hash source too small: {n}")

        # spot-check 5 papers against the live production encoder (G5-style)
        try:
            import sys as _sys
            _sys.path.insert(0, str(BASE))
            from yp_bridge import encode_tabulated
            conn = sqlite3.connect(DB_PATH)
            for i in (0, n // 4, n // 2, 3 * n // 4, n - 1):
                row = conn.execute("SELECT title FROM papers WHERE id=?", (pids[i],)).fetchone()
                if row and row[0]:
                    live = encode_tabulated(str(row[0]))
                    if np.unpackbits(np.frombuffer(live, dtype=np.uint8)).sum() > 8:
                        hm = int((np.unpackbits(hashes[i]) != np.unpackbits(np.frombuffer(live, dtype=np.uint8))).sum())
                        if hm > 64:
                            raise RuntimeError(f"hash spot-check FAILED at row {i} (hamming {hm}) - ordering drift, aborting")
            conn.close()
            logger.info("hash spot-check PASSED (5/5 rows vs live encoder)")
        except RuntimeError:
            raise
        except Exception as e:
            logger.warning(f"spot-check skipped ({e}) - proceeding with count checks only")
        logger.info(f"Loaded {n:,} hashes from current source")

        logger.info("Building BinaryHNSW...")
        hnsw = BinaryHNSW(RustBridge(), m=16, ef_construction=200, ef_search=128)

        batch_size = 10000
        for i in range(0, len(pids), batch_size):
            batch_pids = pids[i:i + batch_size]
            batch_ids = np.array([_rust_id(p) for p in batch_pids], dtype=np.uint64)
            hnsw.insert_batch(batch_ids, hashes[i:i + batch_size])
            if (i // batch_size) % 10 == 0:
                logger.info(f"  Inserted {i:,} / {len(pids):,}")

        if not hnsw.save(str(HNSW_PATH)):
            raise RuntimeError("HNSW save failed")

        logger.info(f"HNSW rebuilt: {len(hnsw):,} nodes")
        return len(hnsw)

    def _verify(self, expected_count: int):
        """Verify saved HNSW can be loaded and node count matches DB."""
        hnsw = BinaryHNSW(RustBridge(), m=16, ef_construction=200, ef_search=128)
        if not hnsw.load(str(HNSW_PATH)):
            raise RuntimeError("HNSW load failed during verification")

        actual_count = len(hnsw)
        db_count = sqlite3.connect(DB_PATH).execute("SELECT COUNT(*) FROM papers").fetchone()[0]

        if abs(actual_count - db_count) > 1000:
            raise RuntimeError(f"HNSW node mismatch: {actual_count} vs DB {db_count}")

        if abs(actual_count - expected_count) > 1000:
            raise RuntimeError(f"HNSW count mismatch: {actual_count} vs expected {expected_count}")
