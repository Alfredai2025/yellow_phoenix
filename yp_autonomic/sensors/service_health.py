"""
🔭 Service Health Sensor
Monitors Flask API and HNSW index file health.
"""
import os
import time
import logging
import urllib.request
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.service_health")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class ServiceHealthSensor(Sensor):
    name = "service_health"
    interval_seconds = 30

    def __init__(self):
        self._api_url = "http://localhost:5001/health"
        self._hnsw_path = BASE_DIR / "data" / "binary_hnsw_arxiv1m_m16.bin"
        self._arxiv_db = BASE_DIR / "data" / "phoenix_arxiv_1m.db"


    def _mesh_is_loaded(self):
        """Check if BinaryHNSW mesh has documents loaded in memory."""
        try:
            from yp_bridge import RustBridge
            b = RustBridge()
            h = b.yp_binary_hnsw_new()
            count = b.yp_binary_hnsw_count(h)
            b.yp_binary_hnsw_free(h)
            return count > 0
        except Exception:
            return False

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_api())
        findings.extend(self._check_hnsw())
        findings.extend(self._check_arxiv_db())
        return findings

    def _check_api(self) -> List[Dict]:
        findings = []
        max_attempts = 3
        backoff = 2  # seconds
        for attempt in range(1, max_attempts + 1):
            try:
                req = urllib.request.Request(self._api_url, method="GET")
                req.add_header("Accept", "application/json")
                with urllib.request.urlopen(req, timeout=22) as resp:
                    if resp.status != 200:
                        if attempt < max_attempts:
                            time.sleep(backoff)
                            continue
                        # Final attempt failed with non-200
                        findings.append({
                            "severity": "HIGH",
                            "category": "service",
                            "type": "api_down",
                            "message": f"Flask API returned status {resp.status} after {max_attempts} attempts",
                            "target": "flask_api:5001",
                            "auto_fixable": True,
                            "status_code": resp.status,
                        })
                        logger.error("Health probe failed after %d attempts: status %d", max_attempts, resp.status)
                        return findings
                    # Success (200)
                    if attempt > 1:
                        logger.info("Health probe succeeded on attempt %d", attempt)
                    return findings
            except Exception as e:
                if attempt < max_attempts:
                    time.sleep(backoff)
                    continue
                # Final attempt failed with exception
                severity = "LOW" if self._mesh_is_loaded() else "CRITICAL"
                findings.append({
                    "severity": severity,
                    "category": "service",
                    "type": "api_unresponsive",
                    "message": f"Flask API unreachable after {max_attempts} attempts: {e}",
                    "target": "flask_api:5001",
                    "auto_fixable": True,
                })
                logger.error("Health probe failed after %d attempts: %s", max_attempts, e)
                return findings
        return findings

    def _check_hnsw(self) -> List[Dict]:
        findings = []
        if not self._hnsw_path.exists():
            findings.append({
                "severity": "LOW" if self._mesh_is_loaded() else "CRITICAL",
                "category": "service",
                "type": "hnsw_missing",
                "message": f"HNSW index file not found: {self._hnsw_path}",
                "target": str(self._hnsw_path),
                "auto_fixable": False,
            })
        else:
            size_mb = self._hnsw_path.stat().st_size / (1024 * 1024)
            if size_mb < 100:  # Expected ~232MB for 1M papers
                findings.append({
                    "severity": "HIGH",
                    "category": "service",
                    "type": "hnsw_corrupt",
                    "message": f"HNSW index suspiciously small: {size_mb:.1f} MB (expected ~232MB)",
                    "target": str(self._hnsw_path),
                    "auto_fixable": False,
                    "size_mb": round(size_mb, 1),
                })
            else:
                # 2026-12-16 diskfix: mtime age alone never makes a static index stale.
                # Check loadability + coverage against the available hash source (cached 6h
                # or on mtime change) so a healthy index is never rebuilt in a loop.
                stale = self._hnsw_coverage_gap()
                if stale is not None:
                    findings.append({
                        "severity": "MEDIUM",
                        "category": "service",
                        "type": "hnsw_stale",
                        "message": stale,
                        "target": str(self._hnsw_path),
                        "auto_fixable": True,
                    })
        return findings

    def _hnsw_coverage_gap(self):
        """Return a reason string if HNSW fails to load or lacks available hashes; else None."""
        try:
            mtime = self._hnsw_path.stat().st_mtime
        except OSError:
            return "HNSW index stat failed"
        cache = getattr(self, "_hnsw_check_cache", None)
        if cache and cache[0] == mtime and (time.time() - cache[1]) < 6 * 3600:
            return cache[2]
        reason = None
        try:
            import numpy as np
            from yp_bridge import RustBridge, BinaryHNSW
            h = BinaryHNSW(RustBridge())
            h.new()
            if not h.load(str(self._hnsw_path)):
                reason = "HNSW index failed to load"
            else:
                nodes = len(h)
                if nodes <= 0:
                    reason = "HNSW index has 0 nodes"
                else:
                    hash_path = self._hnsw_path.parent / "itq_hashes_1m.npy"
                    expected = None
                    if hash_path.exists():
                        expected = int(np.load(hash_path, mmap_mode="r").shape[0])
                    elif self._arxiv_db.exists():
                        import sqlite3
                        con = sqlite3.connect(f"file:{self._arxiv_db}?mode=ro", uri=True)
                        try:
                            expected = int(con.execute("SELECT COUNT(*) FROM papers").fetchone()[0])
                        finally:
                            con.close()
                    if expected and nodes < expected * 0.99:
                        reason = f"HNSW index has {nodes:,} nodes vs {expected:,} available hashes"
        except Exception as e:
            logger.warning("HNSW coverage check error: %s", e)
        self._hnsw_check_cache = (mtime, time.time(), reason)
        return reason

    def _check_arxiv_db(self) -> List[Dict]:
        findings = []
        if not self._arxiv_db.exists():
            findings.append({
                "severity": "LOW" if self._mesh_is_loaded() else "CRITICAL",
                "category": "service",
                "type": "arxiv_db_missing",
                "message": f"ArXiv DB not found: {self._arxiv_db}",
                "target": str(self._arxiv_db),
                "auto_fixable": False,
            })
        return findings
