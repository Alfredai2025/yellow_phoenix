"""
🧠 Yellow Phoenix Autonomic Memory
SQLite-based event + action log with simplified RBAC.
"""
import os
import json
import hashlib
import logging
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
from dataclasses import dataclass
from contextlib import contextmanager

logger = logging.getLogger("yp.autonomic.memory")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
DB_PATH = BASE_DIR / "data" / "yp_autonomic.db"
DB_PATH.parent.mkdir(parents=True, exist_ok=True)

_lock = threading.RLock()

RBAC_HIERARCHY = {"auto": 0, "operator": 1, "admin": 2}

RBAC_MATRIX = {
    "kill": {"auto", "operator", "admin"},
    "restart": {"auto", "operator", "admin"},
    "clean": {"auto", "operator", "admin"},
    "notify": {"auto", "operator", "admin"},
    "heal": {"auto", "operator", "admin"},
    "consolidate": {"auto", "operator", "admin"},
    "retrain_model": {"operator", "admin"},
    "create_experiment": {"auto", "operator", "admin"},
    "halt_ingestion": {"admin"},
    "apply_patch": {"admin"},
    "auto_rewire": {"auto", "operator", "admin"},
    "restart_bridge": {"auto", "operator", "admin"},
    "repair_schema": {"auto", "operator", "admin"},
    "rebuild_hnsw": {"auto", "operator", "admin"},
    "throttle": {"auto", "operator", "admin"},
    "clean_disk": {"auto", "operator", "admin"},
    "none": {"auto", "operator", "admin"},
    "thermal_sleep": {"auto", "operator", "admin"},
    "thermal_wake": {"auto", "operator", "admin"},
}

DUAL_APPROVAL_ACTIONS = {"apply_patch", "halt_ingestion"}
HARD_CAP_OPEN_EVENTS = 500
CIRCUIT_BREAKER_1M = 3
CIRCUIT_BREAKER_1H = 10


@dataclass
class AutonomicEvent:
    sensor: str
    severity: str
    category: str
    finding: Dict[str, Any]
    status: str = "open"
    resolution: str = ""

    def to_dict(self):
        return {
            "sensor": self.sensor,
            "severity": self.severity,
            "category": self.category,
            "finding": self.finding,
            "status": self.status,
            "resolution": self.resolution,
        }


@dataclass
class Decision:
    event_id: int
    action_type: str
    target: str
    reasoning: str
    approved_by: str
    auto_execute: bool
    context: Dict[str, Any]


def rbac_check(action_type: str, proposed_role: str) -> Tuple[bool, str]:
    allowed = RBAC_MATRIX.get(action_type, set())
    if proposed_role not in allowed:
        return False, f"Role '{proposed_role}' not allowed for '{action_type}'"
    return True, "RBAC granted"


@contextmanager
def _get_conn():
    conn = sqlite3.connect(str(DB_PATH), check_same_thread=False, timeout=10.0)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def init_db():
    with _lock, _get_conn() as conn:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.executescript("""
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
        );
        CREATE TABLE IF NOT EXISTS actions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            event_id INTEGER REFERENCES events(id),
            timestamp TEXT DEFAULT CURRENT_TIMESTAMP,
            action_type TEXT NOT NULL,
            target TEXT,
            approved_by TEXT DEFAULT 'auto',
            success BOOLEAN,
            error TEXT
        );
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
        );
        CREATE INDEX IF NOT EXISTS idx_events_status ON events(status);
        CREATE INDEX IF NOT EXISTS idx_events_sensor ON events(sensor);
        CREATE INDEX IF NOT EXISTS idx_events_status_timestamp ON events(status, timestamp);
        CREATE INDEX IF NOT EXISTS idx_actions_event ON actions(event_id);
        CREATE INDEX IF NOT EXISTS idx_learnings_pattern ON learnings(pattern_hash);
        """)
        conn.commit()


class CircuitBreaker:
    def can_execute(self, action_type: str, target: str) -> Tuple[bool, str]:
        with _lock, _get_conn() as conn:
            # fluid-0 2026-12-03: SQLite-side cutoffs — actions.timestamp is
            # CURRENT_TIMESTAMP (space sep); Python isoformat ('T') made every row
            # sort below the cutoff -> breaker never tripped (scan-verified).
            c1m = conn.execute(
                "SELECT COUNT(*) FROM actions WHERE action_type = ? AND target = ? "
                "AND timestamp > datetime('now', '-1 minute')",
                (action_type, target)
            ).fetchone()[0]
            c1h = conn.execute(
                "SELECT COUNT(*) FROM actions WHERE action_type = ? AND target = ? "
                "AND timestamp > datetime('now', '-1 hour')",
                (action_type, target)
            ).fetchone()[0]
        if c1m >= CIRCUIT_BREAKER_1M:
            return False, f"Circuit: {action_type}/{target} exceeded {CIRCUIT_BREAKER_1M}/min"
        if c1h >= CIRCUIT_BREAKER_1H:
            return False, f"Circuit: {action_type}/{target} exceeded {CIRCUIT_BREAKER_1H}/hour"
        return True, "Within limits"

    # fluid-0b 2026-12-03: global storm ceiling (scan prerequisite). Counts the
    # last hour of actions EXCLUDING this ceiling's own refusals (else the window
    # never drains — deadlock). 600/h ~= 2x normal (~320/h with churn); tunable.
    GLOBAL_ACTIONS_1H = 600

    def global_can_execute(self) -> Tuple[bool, str]:
        with _lock, _get_conn() as conn:
            c = conn.execute(
                "SELECT COUNT(*) FROM actions WHERE timestamp > datetime('now', '-1 hour') "
                "AND (error IS NULL OR error NOT LIKE 'Global circuit%')"
            ).fetchone()[0]
        if c >= self.GLOBAL_ACTIONS_1H:
            return False, f"Global circuit: {c} actions/hour >= {self.GLOBAL_ACTIONS_1H}"
        return True, "ok"


class AutonomicMemory:
    def __init__(self):
        init_db()
        self.circuit_breaker = CircuitBreaker()

    def record_event(self, event: AutonomicEvent) -> int:
        with _lock, _get_conn() as conn:
            finding = event.finding
            ftype = finding.get("type", "unknown")
            target = finding.get("target") or finding.get("component") or ""
            cutoff = (datetime.now() - timedelta(hours=24)).isoformat()
            type_like = '%"type": "' + ftype + '"%'
            target_like = '%"' + target + '"%'

            row = conn.execute(
                """SELECT id FROM events
                   WHERE sensor = ? AND severity = ? AND category = ?
                     AND status = 'open' AND timestamp > ?
                     AND finding_json LIKE ? AND finding_json LIKE ?
                   ORDER BY timestamp DESC LIMIT 1""",
                (event.sensor, event.severity, event.category, cutoff, type_like, target_like),
            ).fetchone()
            if row:
                return row["id"]

            cur = conn.execute(
                """INSERT INTO events (sensor, severity, category, finding_json, status)
                   VALUES (?, ?, ?, ?, ?)""",
                (event.sensor, event.severity, event.category,
                 json.dumps(event.finding), event.status),
            )
            conn.commit()
            return cur.lastrowid

    def record_action(self, event_id: int, action_type: str, target: str,
                      approved_by: str, success: bool, error: str = ""):
        with _lock, _get_conn() as conn:
            conn.execute(
                """INSERT INTO actions (event_id, action_type, target, approved_by, success, error)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (event_id, action_type, target, approved_by, success, error),
            )
            conn.commit()

    def get_open_events(self, severity: Optional[str] = None, limit: int = 100) -> List[Dict]:
        with _lock, _get_conn() as conn:
            if severity:
                rows = conn.execute(
                    "SELECT * FROM events WHERE status = 'open' AND severity = ? ORDER BY timestamp DESC LIMIT ?",
                    (severity, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM events WHERE status = 'open' ORDER BY timestamp DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def resolve_cleared_sensor_events(self, sensor_name: str, current_types: set) -> int:
        with _lock, _get_conn() as conn:
            rows = conn.execute(
                "SELECT id, finding_json FROM events WHERE sensor = ? AND status = 'open'",
                (sensor_name,),
            ).fetchall()
            resolved = 0
            for row in rows:
                finding = json.loads(row["finding_json"])
                if finding.get("type", "") not in current_types:
                    conn.execute(
                        "UPDATE events SET status = 'resolved', resolution = 'cleared', resolved_at = ? WHERE id = ?",
                        (datetime.now().isoformat(), row["id"]),
                    )
                    resolved += 1
            conn.commit()
            return resolved

    def resolve_severity_changed_events(self, sensor_name: str, findings: List[Dict]) -> int:
        with _lock, _get_conn() as conn:
            rows = conn.execute(
                "SELECT id, finding_json FROM events WHERE sensor = ? AND status = 'open'",
                (sensor_name,),
            ).fetchall()
            resolved = 0
            for row in rows:
                old_finding = json.loads(row["finding_json"])
                old_sev = old_finding.get("severity", "LOW")
                old_type = old_finding.get("type", "")
                for f in findings:
                    if f.get("type") == old_type and f.get("severity") != old_sev:
                        conn.execute(
                            "UPDATE events SET status = 'resolved', resolution = 'severity_changed', resolved_at = ? WHERE id = ?",
                            (datetime.now().isoformat(), row["id"]),
                        )
                        resolved += 1
                        break
            conn.commit()
            return resolved

    def get_resolved_events_recent(self, sensor_name: str, seconds: int = 60, limit: int = 5) -> List[Dict]:
        cutoff = (datetime.now() - timedelta(seconds=seconds)).isoformat()
        with _lock, _get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE sensor = ? AND status = 'resolved' AND resolved_at > ? ORDER BY resolved_at DESC LIMIT ?",
                (sensor_name, cutoff, limit),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        with _lock, _get_conn() as conn:
            total = conn.execute("SELECT COUNT(*) FROM events").fetchone()[0]
            open_e = conn.execute("SELECT COUNT(*) FROM events WHERE status = 'open'").fetchone()[0]
            critical = conn.execute("SELECT COUNT(*) FROM events WHERE status = 'open' AND severity = 'CRITICAL'").fetchone()[0]
            actions = conn.execute("SELECT COUNT(*) FROM actions").fetchone()[0]
        return {"total_events": total, "open_events": open_e, "critical_open": critical, "total_actions": actions}

    def enforce_event_hard_cap(self):
        with _lock, _get_conn() as conn:
            count = conn.execute("SELECT COUNT(*) FROM events WHERE status = 'open'").fetchone()[0]
            if count > HARD_CAP_OPEN_EVENTS:
                to_resolve = count - HARD_CAP_OPEN_EVENTS
                # SQLite (as shipped on macOS) does not support ORDER BY/LIMIT on
                # UPDATE. Select the oldest open event IDs first, then update them.
                conn.execute(
                    """UPDATE events SET status = 'resolved', resolution = 'hard_cap', resolved_at = ?
                       WHERE id IN (
                           SELECT id FROM events WHERE status = 'open' ORDER BY timestamp LIMIT ?
                       )""",
                    (datetime.now().isoformat(), to_resolve),
                )
                conn.commit()
                logger.warning(f"Hard cap enforced: resolved {to_resolve} oldest open events")

    def resolve_event_ids(self, event_ids: List[int], resolution: str = "manual") -> int:
        """Resolve a list of open events by ID."""
        if not event_ids:
            return 0
        placeholders = ",".join("?" * len(event_ids))
        resolved_at = datetime.now().isoformat()
        with _lock, _get_conn() as conn:
            cur = conn.execute(
                f"""UPDATE events
                    SET status = 'resolved', resolution = ?, resolved_at = ?
                    WHERE status = 'open' AND id IN ({placeholders})""",
                (resolution, resolved_at, *event_ids),
            )
            conn.commit()
            return cur.rowcount

    def resolve_stale_events(self, hours: int = 24) -> int:
        cutoff = (datetime.now() - timedelta(hours=hours)).isoformat()
        with _lock, _get_conn() as conn:
            cur = conn.execute(
                "UPDATE events SET status = 'resolved', resolution = 'stale', resolved_at = ? WHERE status = 'open' AND timestamp < ?",
                (datetime.now().isoformat(), cutoff),
            )
            conn.commit()
            return cur.rowcount

    def aggressive_auto_resolve(self):
        cutoff = (datetime.now() - timedelta(hours=6)).isoformat()
        with _lock, _get_conn() as conn:
            cur = conn.execute(
                """UPDATE events SET status = 'resolved', resolution = 'aggressive', resolved_at = ?
                   WHERE status = 'open' AND severity != 'CRITICAL' AND timestamp < ?""",
                (datetime.now().isoformat(), cutoff),
            )
            conn.commit()
            return cur.rowcount

    def run_daily_maintenance(self):
        with _lock, _get_conn() as conn:
            conn.execute("VACUUM")
            conn.execute("DELETE FROM events WHERE status = 'resolved' AND resolved_at < datetime('now', '-7 days')")
            conn.execute("DELETE FROM actions WHERE timestamp < datetime('now', '-30 days')")
            conn.commit()
            logger.info("Daily maintenance: VACUUM + old records purged")

    def health_check_db_size(self):
        size_mb = DB_PATH.stat().st_size / (1024 * 1024)
        if size_mb > 100:
            logger.warning(f"Autonomic DB size: {size_mb:.1f} MB — consider maintenance")
        return size_mb

    @staticmethod
    def learning_key(sensor: str, category: str, action_type: str) -> str:
        """Canonical distiller key: sha256('sensor:category:action_type')[:32]."""
        raw = f"{sensor}:{category}:{action_type}"
        return hashlib.sha256(raw.encode()).hexdigest()[:32]

    def get_learning(self, sensor: str, category: str, action_type: str) -> Optional[Dict]:
        pattern = f"{sensor}:{category}:{action_type}"
        ph = self.learning_key(sensor, category, action_type)
        with _lock, _get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM learnings WHERE pattern_hash IN (?, ?) ORDER BY (pattern_hash = ?) DESC LIMIT 1",
                (ph, pattern, ph),
            ).fetchone()
            return dict(row) if row else None

    def _retrieval_margin(self, results: List[Dict], k: int = 5) -> List[Dict]:
        """Compute top1-vs-topK distance gap and tag low-confidence results."""
        if not results:
            return results
        # Sort by distance ascending; assume each result has a 'distance' key.
        sorted_results = sorted(results, key=lambda r: r.get("distance", float("inf")))
        if len(sorted_results) < 2:
            return results
        top1 = sorted_results[0].get("distance")
        topk = sorted_results[min(k, len(sorted_results)) - 1].get("distance")
        if top1 is None or topk is None:
            return results
        gap = topk - top1
        low_confidence = gap < 0.05
        if low_confidence:
            for r in results:
                r["low_confidence"] = True
        logger.info(
            f"Retrieval margin: top1={top1:.4f}, top{k}={topk:.4f}, "
            f"gap={gap:.4f}, low_confidence={low_confidence}"
        )
        return results
