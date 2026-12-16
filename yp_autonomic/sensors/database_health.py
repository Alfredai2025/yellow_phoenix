"""
🔭 Database Health Sensor
Monitors SQLite integrity, WAL size, and DB bloat.
"""
import os
import sqlite3
import logging
import time
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.database_health")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class DatabaseHealthSensor(Sensor):
    name = "database_health"
    interval_seconds = 60

    def __init__(self):
        self._db_paths = [
            BASE_DIR / "data" / "phoenix_arxiv_1m.db",
            BASE_DIR / "data" / "yp_autonomic.db",
        ]
        self._unknown_logged = False

    def _unknown_finding(self) -> Dict[str, Any]:
        """Return the neutral 'unknown' finding used when score is uncomputable."""
        return {
            "severity": "INFO",
            "category": "database",
            "type": "health_unknown",
            "message": "No database health findings generated; score uncomputable",
            "target": "all",
            "auto_fixable": False,
        }

    def _log_unknown_once(self, reason: str) -> None:
        """Log the reason for an unknown score once per process run."""
        if not self._unknown_logged:
            logger.info("database_health: emitting unknown status (reason: %s)", reason)
            self._unknown_logged = True

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        alias_resolved = False
        try:
            for db_path in self._db_paths:
                if not db_path.exists():
                    alias = self._resolve_alias(db_path)
                    if alias is not None:
                        logger.info("database_health: alias=%s", alias)
                        db_path = alias
                        alias_resolved = True
                    else:
                        continue
                findings.extend(self._check_integrity(db_path))
                findings.extend(self._check_wal_size(db_path))
                findings.extend(self._check_db_size(db_path))
                if db_path.name == "yp_autonomic.db":
                    findings.extend(self._check_schema(db_path))
        except Exception as e:
            self._log_unknown_once(f"exception during sense: {e}")
            return [self._unknown_finding()]

        if not findings and not alias_resolved:
            self._log_unknown_once("no databases found or all checks skipped")
            findings.append(self._unknown_finding())
        return findings

    def _resolve_alias(self, db_path: Path) -> Path | None:
        """Return the known sibling basename if it exists, else None."""
        alias_names = {
            "phoenix_arxiv_1m.db": "papers_arxiv_1m.db",
            "papers_arxiv_1m.db": "phoenix_arxiv_1m.db",
        }
        alias_name = alias_names.get(db_path.name)
        if alias_name is None:
            return None
        alias_path = db_path.with_name(alias_name)
        if alias_path.exists():
            return alias_path
        return None

    def _check_integrity(self, db_path: Path) -> List[Dict]:
        findings = []
        size = db_path.stat().st_size
        # Per-cycle full-btree integrity_check is O(DB size): a 7.7GB corpus
        # DB takes ~68s (Entries 750/751). Gate by size; large DBs on-demand.
        if size > 2 * 1024**3:  # 2 GiB
            return self._bounded_integrity(db_path, size)
        if size > 1_000_000_000:  # 1 GB
            findings.append({
                "severity": "INFO",
                "category": "database",
                "type": "integrity_skipped_large_db",
                "message": f"integrity_check skipped per-cycle (large DB, on-demand only): {db_path.name}",
                "target": str(db_path),
                "auto_fixable": False,
                "db_name": db_path.name,
            })
            return findings
        try:
            conn = sqlite3.connect(str(db_path), timeout=0.0)
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
            conn.close()
            if result != "ok":
                findings.append({
                    "severity": "CRITICAL",
                    "category": "database",
                    "type": "corruption",
                    "message": f"SQLite integrity check FAILED on {db_path.name}: {result}",
                    "target": str(db_path),
                    "auto_fixable": False,
                    "db_name": db_path.name,
                })
        except Exception as e:
            findings.append({
                "severity": "HIGH",
                "category": "database",
                "type": "corruption",
                "message": f"Could not check integrity of {db_path.name}: {e}",
                "target": str(db_path),
                "auto_fixable": False,
                "db_name": db_path.name,
            })
        return findings

    def _bounded_integrity(self, db_path: Path, size: int) -> List[Dict]:
        """Run PRAGMA quick_check(1) for DBs over 2 GiB to bound runtime."""
        findings = []
        size_gb = size / (1024**3)
        logger.info("database_health: quick_check size=%.2fGB", size_gb)
        try:
            conn = sqlite3.connect(str(db_path), timeout=0.0)
            result = conn.execute("PRAGMA quick_check(1)").fetchone()[0]
            conn.close()
            if result != "ok":
                findings.append({
                    "severity": "CRITICAL",
                    "category": "database",
                    "type": "corruption",
                    "message": f"SQLite quick_check FAILED on {db_path.name}: {result}",
                    "target": str(db_path),
                    "auto_fixable": False,
                    "db_name": db_path.name,
                })
        except Exception as e:
            findings.append({
                "severity": "HIGH",
                "category": "database",
                "type": "corruption",
                "message": f"Could not quick_check {db_path.name}: {e}",
                "target": str(db_path),
                "auto_fixable": False,
                "db_name": db_path.name,
            })
        return findings

    def _check_schema(self, db_path: Path) -> List[Dict]:
        findings = []
        expected_tables = {"events", "actions", "learnings"}
        expected_indexes = {
            "idx_events_status",
            "idx_events_sensor",
            "idx_events_status_timestamp",
            "idx_actions_event",
            "idx_learnings_pattern",
        }
        try:
            conn = sqlite3.connect(str(db_path), timeout=0.0)
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            indexes = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            conn.close()

            missing_tables = expected_tables - tables
            missing_indexes = expected_indexes - indexes
            if missing_tables or missing_indexes:
                details = []
                if missing_tables:
                    details.append(f"missing tables: {sorted(missing_tables)}")
                if missing_indexes:
                    details.append(f"missing indexes: {sorted(missing_indexes)}")
                findings.append({
                    "severity": "HIGH",
                    "category": "database",
                    "type": "schema_missing",
                    "message": f"Schema incomplete on {db_path.name}: {'; '.join(details)}",
                    "target": str(db_path),
                    "auto_fixable": True,
                    "missing_tables": sorted(missing_tables),
                    "missing_indexes": sorted(missing_indexes),
                })
        except Exception as e:
            findings.append({
                "severity": "HIGH",
                "category": "database",
                "type": "schema_missing",
                "message": f"Could not verify schema of {db_path.name}: {e}",
                "target": str(db_path),
                "auto_fixable": False,
            })
        return findings

    def _check_wal_size(self, db_path: Path) -> List[Dict]:
        findings = []
        wal_path = db_path.with_suffix(".db-wal")
        if wal_path.exists():
            wal_size_mb = wal_path.stat().st_size / (1024 * 1024)
            if wal_size_mb > 50:
                findings.append({
                    "severity": "MEDIUM",
                    "category": "database",
                    "type": "wal_bloat",
                    "message": f"WAL file for {db_path.name} is {wal_size_mb:.1f} MB",
                    "target": str(db_path),
                    "auto_fixable": True,
                    "wal_size_mb": round(wal_size_mb, 1),
                    "db_name": db_path.name,
                })
        return findings

    def _check_db_size(self, db_path: Path) -> List[Dict]:
        findings = []
        size_mb = db_path.stat().st_size / (1024 * 1024)

        # For paper DBs, scale the bloat threshold with the number of rows instead
        # of using a hard 2 GB cap. A 1.3 M-paper DB legitimately exceeds 2 GB.
        expected_mb = self._expected_db_size_mb(db_path)
        threshold_mb = max(2000, expected_mb * 1.5)  # 2 GB floor, 1.5x bloat factor

        if size_mb > threshold_mb:
            findings.append({
                "severity": "HIGH",
                "category": "database",
                "type": "db_bloat",
                "message": f"Database {db_path.name} is {size_mb:.1f} MB (threshold {threshold_mb:.1f} MB)",
                "target": str(db_path),
                "auto_fixable": True,
                "size_mb": round(size_mb, 1),
                "threshold_mb": round(threshold_mb, 1),
                "db_name": db_path.name,
            })
        return findings

    def _expected_db_size_mb(self, db_path: Path) -> float:
        """Estimate a sane size from the papers table row count.

        Uses ~2.2 KB per paper as a generous baseline for the current schema.
        Returns 0 if the papers table is absent so the caller falls back to the
        absolute threshold.
        """
        try:
            conn = sqlite3.connect(str(db_path), timeout=0.0)
            tables = {row[0] for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            if "papers" not in tables:
                conn.close()
                return 0.0
            count = conn.execute("SELECT COUNT(*) FROM papers").fetchone()[0]
            conn.close()
            BYTES_PER_PAPER = 2200.0
            return (count * BYTES_PER_PAPER) / (1024 * 1024)
        except Exception as e:
            logger.debug("Could not estimate DB size for %s: %s", db_path.name, e)
            return 0.0
