
"""Mutator — proposes architecture changes based on fitness history.

Reads sensor scores and incident history to generate mutation proposals.
Adapted from red-phoenix EvolutionaryPressure.
"""
import json
import sqlite3
import time
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

@dataclass
class MutationProposal:
    id: str
    target: str          # file or module to change
    mutation_type: str   # "refactor", "optimize", "extend"
    description: str
    diff: str
    risk_score: float    # 0.0–1.0
    rationale: str
    created_at: float = field(default_factory=time.time)

class Mutator:
    """Generates mutation proposals from observed system fitness."""

    def __init__(self, yp_root: str | None = None):
        self.yp_root = Path(yp_root) if yp_root else Path.home() / "yellow_phoenix"
        self.state_path = self.yp_root / "data" / "enterprise_soak_state.json"
        self.proposals_db = self.yp_root / "data" / "mutation_proposals.db"
        self._init_db()

    def _init_db(self):
        conn = sqlite3.connect(str(self.proposals_db))
        conn.execute("""
            CREATE TABLE IF NOT EXISTS proposals (
                id TEXT PRIMARY KEY,
                target TEXT,
                mutation_type TEXT,
                description TEXT,
                diff TEXT,
                risk_score REAL,
                rationale TEXT,
                status TEXT DEFAULT 'pending',
                created_at REAL,
                reviewed_at REAL
            )
        """)
        # 2026-11-30 dedup migration: repetition counter for identical proposals
        cols = [r[1] for r in conn.execute("PRAGMA table_info(proposals)")]
        if "seen_count" not in cols:
            conn.execute("ALTER TABLE proposals ADD COLUMN seen_count INTEGER DEFAULT 1")
        conn.commit()
        conn.close()

    def generate_proposals(self) -> list[MutationProposal]:
        """Analyze current state and propose mutations."""
        proposals = []
        state = self._load_state()
        scores = state.get("sensor_scores", {})

        # Rule 1: If a sensor has score < -5, propose replacing its actuator
        for sensor_name, data in scores.items():
            if data.get("score", 0) < -5:
                proposals.append(MutationProposal(
                    id=f"replace_{sensor_name}_{int(time.time())}",
                    target=f"yp_autonomic/actuators/{sensor_name}.py",
                    mutation_type="refactor",
                    description=f"Replace failing actuator for {sensor_name}",
                    diff=f"# TODO: generate diff for {sensor_name} refactor",
                    risk_score=0.45,
                    rationale=f"Sensor {sensor_name} score {data['score']:.1f} indicates chronic failure"
                ))

        # Rule 2: If sleep_current > 60 and no events, propose event-driven replacement
        sleep = state.get("sleep_current", 10)
        if sleep > 60:
            proposals.append(MutationProposal(
                id=f"event_drive_{int(time.time())}",
                target="yp_autonomic/event_router.py",
                mutation_type="optimize",
                description="Replace polling with event-driven sensors",
                diff="# TODO: fsevents wiring",
                risk_score=0.35,
                rationale="System is over-polling; event-driven would reduce CPU"
            ))

        # Rule 3: If REAL tracked-event backlog > 50, propose janitor tuning.
        # 2026-11-30 fix: was state["cycle_count"] — a monotonic loop counter
        # mislabeled as "backlog"; it fired every cycle forever (7,500 identical
        # proposals). event_decay_rates tracks live events: empty = no backlog.
        backlog = len(state.get("event_decay_rates", {}))
        if backlog > 50:
            proposals.append(MutationProposal(
                id=f"janitor_tune_{int(time.time())}",
                target="yp_autonomic/enterprise_soak.py",
                mutation_type="optimize",
                description="Tighten janitor thresholds to reduce backlog",
                diff="# TODO: threshold adjustment",
                risk_score=0.25,
                rationale="Event backlog indicates janitor is too conservative"
            ))

        self._store_proposals(proposals)
        return proposals

    def _load_state(self) -> dict:
        try:
            with open(self.state_path, "r") as f:
                return json.load(f)
        except Exception:
            return {}

    def _store_proposals(self, proposals: list[MutationProposal]):
        conn = sqlite3.connect(str(self.proposals_db))
        for p in proposals:
            # 2026-11-30 dedup gate ("realize it is the same thing"): an identical
            # pending idea bumps its repetition counter instead of refiling —
            # repetition becomes evidence (a stuck rule), not fake new ideas.
            row = conn.execute(
                "SELECT id FROM proposals WHERE target=? AND description=? AND status='pending' LIMIT 1",
                (p.target, p.description),
            ).fetchone()
            if row:
                conn.execute(
                    "UPDATE proposals SET seen_count=COALESCE(seen_count,1)+1, created_at=? WHERE id=?",
                    (p.created_at, row[0]),
                )
            else:
                conn.execute(
                    "INSERT INTO proposals (id, target, mutation_type, description, diff, risk_score, rationale, created_at, seen_count) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1)",
                    (p.id, p.target, p.mutation_type, p.description, p.diff, p.risk_score, p.rationale, p.created_at)
                )
        conn.commit()
        conn.close()

    def list_pending(self) -> list[dict]:
        conn = sqlite3.connect(str(self.proposals_db))
        cur = conn.execute("SELECT * FROM proposals WHERE status='pending' ORDER BY risk_score ASC")
        rows = [dict(r) for r in cur.fetchall()]
        conn.close()
        return rows
