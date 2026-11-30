import time
from yp_autonomic.replication.guardian import Guardian
import json
import hashlib
import os
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Dict, List
from datetime import datetime

logger = logging.getLogger("yp.autonomic.enterprise")


class EnterpriseSoakController:
    """Intelligent equilibrium with enterprise safety. Hybrid: event-driven + adaptive polling."""

    KILL_SWITCH_PATH = "data/kill_switch.flag"
    AUDIT_PATH = "logs/enterprise_soak_audit.jsonl"
    STATE_PATH = "data/enterprise_soak_state.json"
    CIRCUIT_BREAKER_THRESHOLD = 3
    MAX_BACKLOG = 50
    THERMAL_COOLDOWN_STATE = 2

    def __init__(self, agent):
        self.agent = agent
        self._agent = agent
        self.state = self._load_state()
        self._last_audit_hash = "0" * 64
        self._circuit_breakers = {}
        self._guardian = Guardian()
        self._ensure_paths()

    def _ensure_paths(self):
        Path(self.AUDIT_PATH).parent.mkdir(parents=True, exist_ok=True)
        Path(self.STATE_PATH).parent.mkdir(parents=True, exist_ok=True)

    def _state_path(self) -> Path:
        base = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
        return base / self.STATE_PATH

    def _default_state(self):
        return {
            "sleep_base": 10.0,
            "sleep_current": 10.0,
            "sensor_scores": {},
            "thermal_curve": {"0": 1.0, "1": 1.5, "2": 3.0},
            "event_decay_rates": {},
            "last_problem_at": 0,
            "cycle_count": 0,
            "_checksum": ""
        }

    def _checksum(self, data: dict) -> str:
        payload = {k: v for k, v in data.items() if k != "_checksum"}
        return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()

    def _load_state(self):
        path = self._state_path()
        try:
            if not path.exists():
                return self._default_state()
            with open(path, "r") as f:
                data = json.load(f)
            if data.get("_checksum") != self._checksum(data):
                logger.error("[ENTERPRISE] Checksum mismatch — rolling back.")
                return self._rollback_state()
            return data
        except Exception as e:
            logger.error(f"[ENTERPRISE] Load failed: {e}. Defaults.")
            return self._default_state()

    def _rollback_state(self):
        bak = self._state_path().with_suffix(".json.bak")
        if bak.exists():
            with open(bak, "r") as f:
                return json.load(f)
        return self._default_state()

    def _save_state(self):
        path = self._state_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            self.state["_checksum"] = self._checksum(self.state)
            tmp = path.with_suffix(".json.tmp")
            with open(tmp, "w") as f:
                json.dump(self.state, f, indent=2)
            os.replace(tmp, path)
            shutil.copy2(path, path.with_suffix(".json.bak"))
        except Exception as e:
            logger.error(f"[ENTERPRISE] Save state failed: {e}")

    def _audit(self, event: dict):
        event["_t"] = time.time()
        event["_prev_hash"] = self._last_audit_hash
        line = json.dumps(event, sort_keys=True)
        self._last_audit_hash = hashlib.sha256(line.encode()).hexdigest()
        event["_hash"] = self._last_audit_hash
        with open(self.AUDIT_PATH, "a") as f:
            f.write(json.dumps(event) + "\n")

    def kill_switch_active(self) -> bool:
        return Path(self.KILL_SWITCH_PATH).exists()

    def _thermal_state(self) -> int:
        try:
            out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True, timeout=2)
            for line in out.stdout.splitlines():
                if "Thermal state" in line:
                    return int(line.split(":")[-1].strip())
        except Exception:
            pass
        return 0

    def adaptive_sleep(self, elapsed: float, event_count: int) -> float:
        if self.kill_switch_active():
            self._audit({"type": "safe_mode", "sleep": 300.0})
            return 300.0

        now = time.time()
        last_problem = self.state.get("last_problem_at", 0)
        gap = now - last_problem if last_problem else 3600

        if gap > self.state["sleep_current"] * 2 and event_count == 0:
            self.state["sleep_current"] = min(120.0, self.state["sleep_current"] * 1.1)
        elif event_count > 0:
            self.state["sleep_current"] = max(10.0, self.state["sleep_current"] * 0.8)

        thermal = self._thermal_state()
        mul = self.state["thermal_curve"].get(str(thermal), 1.0)
        sleep = max(2.0, (self.state["sleep_current"] - elapsed) * mul)
        self._audit({"type": "sleep", "thermal": thermal, "sleep": sleep, "events": event_count})
        return sleep

    def sensor_gate(self, sensor_name: str, cost_ms: float = 0.0, found: bool = False) -> bool:
        if self.kill_switch_active() and sensor_name not in {"query_load"}:
            return False
        if self._circuit_breakers.get(sensor_name, 0) >= self.CIRCUIT_BREAKER_THRESHOLD:
            return False
        if self._thermal_state() >= self.THERMAL_COOLDOWN_STATE and cost_ms > 50:
            return False

        scores = self.state.setdefault("sensor_scores", {})
        entry = scores.setdefault(sensor_name, {"tp": 0, "fp": 0, "cost": 0.0, "runs": 0})
        entry["runs"] += 1
        entry["cost"] += cost_ms
        if found:
            entry["tp"] += 1
        else:
            entry["fp"] += 1

        avg_cost = entry["cost"] / max(entry["runs"], 1)
        value = entry["tp"] * 10 - entry["fp"] * 2
        score = value / (avg_cost + 1.0)

        if score > 5.0 or sensor_name in {"query_load", "database_health"}:
            return True
        if score > 1.0:
            return self.state.get("cycle_count", 0) % 5 == 0
        if entry["runs"] > 50 and score <= 0:
            logger.info(f"[ENTERPRISE] Demoting {sensor_name} to on-demand.")
            return False
        return self.state.get("cycle_count", 0) % 3 == 0

    def record_sensor_failure(self, sensor_name: str):
        self._circuit_breakers[sensor_name] = self._circuit_breakers.get(sensor_name, 0) + 1
        self._audit({"type": "circuit_breaker_inc", "sensor": sensor_name, "count": self._circuit_breakers[sensor_name]})

    def _event_age(self, ev: dict, now: float) -> float:
        ts_str = ev.get("timestamp", "")
        try:
            created = datetime.fromisoformat(ts_str).timestamp()
        except Exception:
            created = now
        return now - created

    def update_sensor_score(self, sensor_name: str, grade: str):
        """Adjust sensor priority based on post-action grade."""
        scores = self.state.setdefault("sensor_scores", {})
        entry = scores.setdefault(sensor_name, {})
        entry.setdefault("score", 0.0)
        entry.setdefault("failures", 0)
        if grade in ("A", "B"):
            entry["score"] += 2.0
        elif grade == "C":
            entry["score"] += 0.0
        else:
            entry["score"] -= 3.0
            entry["failures"] += 1
        self._save_state()

    def event_janitor(self, events: List[dict]) -> List[dict]:
        now = time.time()
        kept = []
        archived = []
        for ev in events:
            age = self._event_age(ev, now)
            resolved_at_str = ev.get("resolved_at")
            resolved = None
            if resolved_at_str:
                try:
                    resolved = datetime.fromisoformat(resolved_at_str).timestamp()
                except Exception:
                    pass
            severity = ev.get("severity", "LOW")
            ev_type = ev.get("type", "unknown")
            decay_rates = self.state.setdefault("event_decay_rates", {})
            avg_resolve = decay_rates.get(ev_type, 300)

            if resolved and (now - resolved) > avg_resolve:
                archived.append(ev)
            elif severity in ("LOW", "MEDIUM") and age > avg_resolve * 2:
                archived.append(ev)
            elif age > 3600:
                archived.append(ev)
            else:
                kept.append(ev)

        if len(kept) > self.MAX_BACKLOG:
            kept.sort(key=lambda e: {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}.get(e.get("severity", "LOW"), 4))
            archived.extend(kept[self.MAX_BACKLOG:])
            kept = kept[:self.MAX_BACKLOG]

        if archived:
            self._audit({"type": "janitor", "archived": len(archived), "kept": len(kept)})
        return kept

    def record_problem(self):
        self.state["last_problem_at"] = time.time()

    def sensor_cascade_health(self) -> float:
        """Vault distribution health score. 0.0–1.0."""
        agent = getattr(self, '_agent', None)
        # agent may be YPEngine directly, or an AutonomicAgent wrapper
        engine = getattr(agent, '_engine', None) or agent
        if not engine or not getattr(engine, '_holo_cascade_ptr', None):
            return 0.5
        bridge = engine.rust
        ptr = engine._holo_cascade_ptr
        n_mirrors = bridge.holo_cascade_len(ptr)
        n_vaults = bridge.holo_cascade_vaults(ptr)
        if n_vaults == 0:
            return 0.5
        density = n_mirrors / n_vaults
        if 2 <= density <= 20:
            return 0.95
        elif 1 <= density < 2:
            return 0.7
        elif 20 < density <= 100:
            return 0.6
        elif density < 1:
            return 0.3
        return 0.2

    def actuator_cascade_maintenance(self, force=False):
        """Gravity + auto-tune when fragmentation is poor."""
        agent = getattr(self, '_agent', None)
        # agent may be YPEngine directly, or an AutonomicAgent wrapper
        engine = getattr(agent, '_engine', None) or agent
        if not engine or not getattr(engine, '_holo_cascade_ptr', None):
            return False, "No cascade"
        health = self.sensor_cascade_health()
        if force or health < 0.5:
            try:
                ok, msg = engine.cascade_rebalance(force=force)
                new_health = self.sensor_cascade_health()
                return ok, f"{msg} | health {health:.2f} -> {new_health:.2f}"
            except Exception as e:
                return False, f"Cascade rebalance failed: {e}"
        return True, f"Cascade healthy ({health:.2f}) — no action"

    def cycle_end(self):
        self.state["cycle_count"] = self.state.get("cycle_count", 0) + 1
        self._save_state()
