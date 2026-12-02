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
                with urllib.request.urlopen(req, timeout=5) as resp:
                    if resp.status != 200:
                        if attempt < max_attempts:
                            logger.warning(
                                "Health probe attempt %d returned %d, retrying in %ds",
                                attempt, resp.status, backoff
                            )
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
                    logger.warning(
                        "Health probe attempt %d failed: %s, retrying in %ds",
                        attempt, e, backoff
                    )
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
            age_hours = (time.time() - self._hnsw_path.stat().st_mtime) / 3600
            if age_hours > 24:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "service",
                    "type": "hnsw_stale",
                    "message": f"HNSW index is {age_hours:.1f} hours old",
                    "target": str(self._hnsw_path),
                    "auto_fixable": True,
                    "age_hours": round(age_hours, 1),
                })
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
        return findings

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
