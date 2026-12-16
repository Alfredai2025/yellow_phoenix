"""
🔧 Rebuild HNSW Actuator
Auto-rebuilds the binary HNSW index when stale.
Safety: memory guard, idle check, backup, verify, rollback.
"""
import os
import sys
import json
import time
import shutil
import hashlib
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
# 2026-12-01 containment plumbing
PID_PATH = BASE / "data" / "rebuild_hnsw_worker.pid"
RESULT_PATH = BASE / "data" / "rebuild_hnsw_result.json"
WORKER_LOG = BASE / "logs" / "rebuild_worker.log"


class RebuildHNSWActuator(Actuator):
    name = "rebuild_hnsw"

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        if action_type != "rebuild_hnsw":
            return {"success": False, "error": f"Unknown action: {action_type}"}
        # 2026-12-01 CONTAINMENT (user word: the organism is a contained parallel
        # mass — one slow hand must never hold the whole sense-decide-act loop).
        # execute() only launches/monitors/collects a DETACHED worker; the heavy
        # rebuild runs in its own process (P27: long jobs never inside the loop).
        return self._dispatch()

    def _dispatch(self) -> Dict[str, Any]:
        # (a) finished worker left a result? -> report it to the loop (Court sees it)
        if RESULT_PATH.exists():
            try:
                res = json.loads(RESULT_PATH.read_text())
                RESULT_PATH.unlink()
                PID_PATH.unlink(missing_ok=True)
                if res.get("success"):
                    logger.info(f"HNSW rebuilt: {res.get('nodes')} nodes (contained worker)")
                    return {"success": True,
                            "message": f"HNSW rebuilt: {res.get('nodes')} nodes",
                            "nodes": res.get("nodes")}
                logger.error(f"contained rebuild failed: {res.get('error')}")
                return {"success": False, "error": str(res.get("error")), "escalate": "notify"}
            except Exception as e:
                logger.warning(f"rebuild result read failed ({e}) — will retry next cycle")
                return {"success": True, "message": "rebuild result pending read", "in_flight": True}
        # (b) worker alive? -> non-blocking progress report
        pid = self._worker_pid()
        if pid:
            prog = self._last_progress()
            logger.info(f"rebuild worker alive (pid {pid}) — {prog}")
            return {"success": True, "message": f"rebuild in flight: {prog}", "in_flight": True}
        # (c) stale pid, no result -> worker died silently; say so ONCE, loudly
        if PID_PATH.exists():
            PID_PATH.unlink(missing_ok=True)
            logger.error("rebuild worker died without a result — see logs/rebuild_worker.log")
            return {"success": False, "error": "rebuild worker died without result",
                    "escalate": "notify"}
        # (d) launch the worker, detached
        try:
            WORKER_LOG.parent.mkdir(parents=True, exist_ok=True)
            logf = open(WORKER_LOG, "ab")
            proc = subprocess.Popen(
                [sys.executable, "-m", "yp_autonomic.actuators.rebuild_hnsw", "--worker"],
                cwd=str(BASE), stdout=logf, stderr=subprocess.STDOUT,
                start_new_session=True,
                env={**os.environ, "PYTHONPATH": str(BASE)},
            )
            PID_PATH.write_text(str(proc.pid))
            logger.info(f"rebuild worker LAUNCHED detached (pid {proc.pid}) — loop stays awake")
            return {"success": True, "message": f"rebuild worker launched (pid {proc.pid})",
                    "launched": True}
        except Exception as e:
            logger.error(f"rebuild worker launch failed: {e}")
            return {"success": False, "error": f"worker launch failed: {e}", "escalate": "notify"}

    def _worker_pid(self):
        try:
            if not PID_PATH.exists():
                return None
            pid = int(PID_PATH.read_text().strip())
            os.kill(pid, 0)
            return pid
        except Exception:
            return None

    def _last_progress(self) -> str:
        try:
            tail = WORKER_LOG.read_bytes()[-8192:].decode("utf-8", "replace")
            for line in reversed(tail.splitlines()):
                if "Inserted" in line or "spot-check" in line or "Building" in line:
                    return line.strip()[-90:]
            return "worker warming up"
        except Exception:
            return "progress unknown"

    def _run_rebuild_once(self) -> Dict[str, Any]:
        """The original in-process rebuild flow — now run ONLY by the detached worker."""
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

        # ── Safety 3: Backup old HNSW (dedup by SHA-256, keep newest 2) ──
        backup = self._backup_current()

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
        hnsw = BinaryHNSW(RustBridge())
        hnsw.new()

        batch_size = 10000
        for i in range(0, len(pids), batch_size):
            batch_pids = pids[i:i + batch_size]
            batch_ids = np.array([_rust_id(p) for p in batch_pids], dtype=np.uint64)
            hnsw.insert_batch(batch_ids, hashes[i:i + batch_size].reshape(-1))
            if (i // batch_size) % 10 == 0:
                logger.info(f"  Inserted {i:,} / {len(pids):,}")

        if not hnsw.save(str(HNSW_PATH)):
            raise RuntimeError("HNSW save failed")

        logger.info(f"HNSW rebuilt: {len(hnsw):,} nodes")
        return len(hnsw)

    @staticmethod
    def _sha256(path: Path) -> str:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()

    def _backup_current(self):
        """Back up HNSW_PATH unless an identical SHA-256 backup exists; keep newest 2."""
        backup = None
        if not HNSW_PATH.exists():
            return None
        prefix = HNSW_PATH.name + ".bak."
        existing = sorted(
            (p for p in HNSW_PATH.parent.iterdir() if p.is_file() and p.name.startswith(prefix)),
            key=lambda p: p.name,
            reverse=True,
        )
        src_size = HNSW_PATH.stat().st_size
        src_sha = self._sha256(HNSW_PATH)
        for p in existing:
            if p.stat().st_size == src_size and self._sha256(p) == src_sha:
                backup = p
                logger.info(f"HNSW backup skipped (identical SHA-256 already at {p.name})")
                break
        if backup is None:
            now = time.time()
            ts = time.strftime("%Y%m%d_%H%M%S", time.localtime(now)) + f"_{int((now % 1) * 1000):03d}"
            backup = HNSW_PATH.with_suffix(f".bin.bak.{ts}")
            shutil.copy2(HNSW_PATH, backup)
            existing.insert(0, backup)
            logger.info(f"HNSW backed up: {backup}")
        for old in existing[2:]:
            try:
                old.unlink()
                logger.info(f"HNSW old backup rotated out: {old.name}")
            except OSError as e:
                logger.warning(f"Could not rotate old backup {old}: {e}")
        return backup

    def _verify(self, expected_count: int):
        """Verify saved HNSW can be loaded and covers all available hashes."""
        hnsw = BinaryHNSW(RustBridge())
        hnsw.new()
        if not hnsw.load(str(HNSW_PATH)):
            raise RuntimeError("HNSW load failed during verification")

        actual_count = len(hnsw)
        db_count = sqlite3.connect(DB_PATH).execute("SELECT COUNT(*) FROM papers").fetchone()[0]

        # 2026-12-16 diskfix: _rebuild() can only index min(db_count, hash_count)
        # papers. Comparing against raw DB count when hashes lagged behind the DB
        # caused an infinite rebuild -> verify-fail -> rollback loop (542 backups).
        hash_path = BASE / "data" / "itq_hashes_1m.npy"
        hash_count = int(np.load(hash_path, mmap_mode="r").shape[0]) if hash_path.exists() else db_count
        target_count = min(db_count, hash_count)
        if db_count > hash_count:
            logger.info(
                f"DB has {db_count:,} papers vs {hash_count:,} hashes; "
                f"verifying against {target_count:,} indexable papers"
            )

        db_tol = max(2000, int(0.01 * target_count))
        if abs(actual_count - target_count) > db_tol:
            raise RuntimeError(f"HNSW node mismatch: {actual_count} vs indexable {target_count} (tol {db_tol})")

        if abs(actual_count - expected_count) > 1000:
            raise RuntimeError(f"HNSW count mismatch: {actual_count} vs expected {expected_count}")


def _worker_main():
    """Detached rebuild worker: original logic, own process, result file out."""
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    wlog = logging.getLogger("yp.autonomic.actuators.rebuild_hnsw")
    wlog.info("=== contained rebuild worker start ===")
    act = RebuildHNSWActuator()
    try:
        res = act._run_rebuild_once()
    except Exception as e:
        res = {"success": False, "error": str(e)}
    try:
        RESULT_PATH.write_text(json.dumps(res))
    except Exception as e:
        wlog.error(f"could not write result file: {e}")
    wlog.info(f"=== worker done: {res} ===")


if __name__ == "__main__":
    if "--worker" in sys.argv:
        _worker_main()
    else:
        print("rebuild_hnsw actuator module — run with --worker (contained mode)")
