"""
🔧 Database Actuator
VACUUM, WAL checkpoint, integrity check for SQLite databases.
"""
import os
import sqlite3
import logging
import time
from pathlib import Path
from typing import Dict, Any

from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.database")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class DatabaseActuator(Actuator):
    name = "database"

    COOLDOWN_SECONDS = 600      # 10 min between real consolidations
    HEARTBEAT_INTERVAL = 1800   # 30 min heartbeat log
    MIN_BLOAT_MB = 50           # Don't bother if < 50 MB to reclaim

    def __init__(self):
        self._last_consolidation = 0.0
        self._last_heartbeat = 0.0

    def should_fire(self, context: Dict[str, Any]) -> bool:
        """Event-driven gate: only run consolidation when there's real work."""
        now = time.time()
        size_mb = context.get("size_mb", 0)
        threshold_mb = context.get("threshold_mb", 2000)

        # Rough estimate of actual bloat above the expected (un-bloated) size.
        expected_mb = threshold_mb / 1.5
        bloat_mb = max(0.0, size_mb - expected_mb)

        # 1. Heartbeat: log alive status even when idle
        if now - self._last_heartbeat > self.HEARTBEAT_INTERVAL:
            self._last_heartbeat = now
            logger.info("[DB_ACTUATOR] Heartbeat: no consolidation needed")

        # 2. Real work: only fire if bloat exceeds minimum
        if bloat_mb < self.MIN_BLOAT_MB:
            return False

        # 3. Cooldown: don't hammer the DB
        if now - self._last_consolidation < self.COOLDOWN_SECONDS:
            logger.info(
                f"[DB_ACTUATOR] Bloat {bloat_mb:.1f} MB detected but cooldown active "
                f"({self.COOLDOWN_SECONDS - (now - self._last_consolidation):.0f}s left)"
            )
            return False

        return True

    def heartbeat(self):
        """No-op liveness proof when the actuator is idle."""
        now = time.time()
        if now - self._last_heartbeat > self.HEARTBEAT_INTERVAL:
            self._last_heartbeat = now
            logger.info("[DB_ACTUATOR] Heartbeat: idle, consolidation not needed")

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")

        if action_type == "heal":
            return self._heal_database(target, context)
        elif action_type == "consolidate":
            if not self.should_fire(context):
                return {
                    "success": True,
                    "message": "Consolidation skipped: cooldown active or bloat below threshold",
                    "skipped": True,
                }
            result = self._consolidate_database(target, context)
            if result.get("success"):
                self._last_consolidation = time.time()
            return result
        elif action_type == "repair_schema":
            return self._repair_schema(target, context)
        else:
            return {"success": False, "error": f"Unknown database action: {action_type}"}

    def _heal_database(self, target: str, context: Dict) -> Dict[str, Any]:
        db_path = Path(target)
        if not db_path.exists():
            return {"success": False, "error": f"DB not found: {db_path}"}

        try:
            conn = sqlite3.connect(str(db_path), timeout=10.0)
            result = conn.execute("PRAGMA integrity_check").fetchone()[0]
            conn.close()

            if result == "ok":
                return {
                    "success": True,
                    "message": f"Integrity check passed for {db_path.name}",
                    "integrity": "ok",
                }
            else:
                conn = sqlite3.connect(str(db_path), timeout=10.0)
                conn.execute("REINDEX")
                conn.close()
                return {
                    "success": True,
                    "message": f"REINDEX executed on {db_path.name} (integrity was: {result})",
                    "integrity": result,
                    "recovery": "REINDEX",
                }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _repair_schema(self, target: str, context: Dict) -> Dict[str, Any]:
        """Auto-repair SQLite schema: create missing tables and indexes."""
        db_path = Path(target)
        if not db_path.exists():
            return {"success": False, "error": f"DB not found: {db_path}"}

        fixes = []
        try:
            conn = sqlite3.connect(str(db_path), timeout=10.0)
            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            existing = {row[0] for row in cursor.fetchall()}

            EXPECTED_SCHEMA = {
                "events": """
                    CREATE TABLE IF NOT EXISTS events (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                        sensor TEXT NOT NULL,
                        severity TEXT NOT NULL,
                        category TEXT NOT NULL,
                        finding_json TEXT NOT NULL,
                        status TEXT DEFAULT 'open',
                        resolution TEXT,
                        resolved_at TEXT
                    )
                """,
                "actions": """
                    CREATE TABLE IF NOT EXISTS actions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        event_id INTEGER REFERENCES events(id),
                        timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
                        action_type TEXT NOT NULL,
                        target TEXT,
                        approved_by TEXT DEFAULT 'auto',
                        success BOOLEAN,
                        error TEXT
                    )
                """,
                "learnings": """
                    CREATE TABLE IF NOT EXISTS learnings (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        pattern_hash TEXT UNIQUE NOT NULL,
                        sensor TEXT,
                        category TEXT,
                        action_type TEXT,
                        attempts INTEGER DEFAULT 0,
                        successes INTEGER DEFAULT 0,
                        success_rate REAL DEFAULT 0.0,
                        last_attempt TEXT
                    )
                """,
            }

            for table, ddl in EXPECTED_SCHEMA.items():
                if table not in existing:
                    conn.executescript(ddl)
                    fixes.append(f"Created missing table: {table}")

            cursor = conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
            existing_indexes = {row[0] for row in cursor.fetchall()}
            EXPECTED_INDEXES = [
                ("idx_events_status", "CREATE INDEX IF NOT EXISTS idx_events_status ON events(status)"),
                ("idx_events_sensor", "CREATE INDEX IF NOT EXISTS idx_events_sensor ON events(sensor)"),
                ("idx_events_status_timestamp", "CREATE INDEX IF NOT EXISTS idx_events_status_timestamp ON events(status, timestamp)"),
                ("idx_actions_event", "CREATE INDEX IF NOT EXISTS idx_actions_event ON actions(event_id)"),
                ("idx_learnings_pattern", "CREATE INDEX IF NOT EXISTS idx_learnings_pattern ON learnings(pattern_hash)"),
            ]
            for idx_name, ddl in EXPECTED_INDEXES:
                if idx_name not in existing_indexes:
                    conn.execute(ddl)
                    fixes.append(f"Created missing index: {idx_name}")

            conn.commit()
            conn.close()

            if fixes:
                return {
                    "success": True,
                    "message": f"Schema repaired: {len(fixes)} fix(es)",
                    "fixes": fixes,
                }
            return {
                "success": True,
                "message": "Schema intact — no repairs needed",
                "fixes": [],
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _consolidate_database(self, target: str, context: Dict) -> Dict[str, Any]:
        db_path = Path(target)
        if not db_path.exists():
            return {"success": False, "error": f"DB not found: {db_path}"}

        try:
            before_size = db_path.stat().st_size
            wal_path = db_path.with_suffix(".db-wal")
            wal_before_mb = (
                wal_path.stat().st_size / (1024 * 1024) if wal_path.exists() else 0.0
            )

            conn = sqlite3.connect(str(db_path), timeout=30.0)
            # Always checkpoint first so any existing WAL is truncated before we measure.
            conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

            # VACUUM only reclaims free pages. If the freelist is empty on a
            # fully-packed DB, it will rewrite the file for no size benefit and
            # generate a large WAL. Skip it in that case.
            free_pages = conn.execute("PRAGMA freelist_count").fetchone()[0]
            page_size = conn.execute("PRAGMA page_size").fetchone()[0]
            vacuumed = False
            if free_pages * page_size > 10 * 1024 * 1024:  # > 10 MB of free space
                conn.execute("VACUUM")
                vacuumed = True
                # VACUUM in WAL mode leaves a fresh WAL behind; truncate it.
                conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")

            conn.close()

            after_size = db_path.stat().st_size
            saved = before_size - after_size
            wal_after_mb = (
                wal_path.stat().st_size / (1024 * 1024) if wal_path.exists() else 0.0
            )

            msg_parts = [f"checkpointed WAL {wal_before_mb:.1f} -> {wal_after_mb:.1f} MB"]
            if vacuumed:
                msg_parts.append(f"VACUUM saved {saved / (1024*1024):.1f} MB")
            else:
                msg_parts.append(f"skipped VACUUM ({free_pages} free pages)")

            return {
                "success": True,
                "message": f"Consolidated {db_path.name}: {', '.join(msg_parts)}",
                "before_size_mb": round(before_size / (1024*1024), 1),
                "after_size_mb": round(after_size / (1024*1024), 1),
                "saved_mb": round(saved / (1024*1024), 1),
                "wal_before_mb": round(wal_before_mb, 1),
                "wal_after_mb": round(wal_after_mb, 1),
                "vacuumed": vacuumed,
                "free_pages": free_pages,
            }
        except Exception as e:
            return {"success": False, "error": str(e)}
