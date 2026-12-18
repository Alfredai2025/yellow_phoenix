"""
🧠 Yellow Phoenix Autonomic Agent
Core SIE loop: Sense → Correlate → Decide → Execute → Memory
With Immune System: Reflex + Predictive Preemption + Disk Pressure
"""
import os
import gc
import json
import time
import signal
import subprocess
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.memory import AutonomicMemory, AutonomicEvent
from yp_autonomic.cortex.decision import RuleBasedCortex
from yp_autonomic.cortex.correlation import CrossCorrelationEngine
from yp_autonomic.governor import SafetyGovernor
from yp_autonomic.meta_review import meta_review_decision, grade_action
from yp_autonomic.holographic_memory import HolographicMemory
from yp_autonomic.semantic_memory import SemanticMemory  # wire-1 2026-12-03 (restore)
from yp_autonomic.cortex.court import Court, Verdict
from yp_autonomic.cortex.causal import DynamicCausalEngine
from yp_autonomic.sandbox import SelfModificationSandbox
from yp_autonomic.immune import ReflexArc, PredictivePreemption, DiskPressureImmunity
from yp_autonomic.immune.predictive_preemption import CausalPredictivePreemption
from yp_autonomic.sensors import Sensor
from yp_autonomic.sensors.lid_sensor import LidSensor
from yp_autonomic.replication.mutator import Mutator
from yp_autonomic.replication.predictor import Predictor
from yp_autonomic.sensors.event_driven import EventDrivenSensor
from yp_autonomic.actuators import Actuator
from yp_autonomic.actuators.release_memory import ReleaseMemoryActuator
from yp_autonomic.actuators.cool import CoolActuator
from yp_autonomic.actuators.clean_disk import CleanDiskActuator
from yp_autonomic.enterprise_soak import EnterpriseSoakController

logger = logging.getLogger("yp.autonomic.agent")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
PID_FILE = BASE_DIR / ".pid_yp_autonomic"


class AutonomicAgent:
    """Main autonomic orchestrator. 10-second tick loop with immune system."""

    _SEVERITY_CAP = {"CRITICAL": 100, "HIGH": 50, "MEDIUM": 25, "LOW": 10}
    _SEVERITY_ORDER = {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}
    _MAX_TOTAL_FINDINGS_PER_SENSOR = 30
    _STARTUP_STAGGER_SECONDS = 60

    def __init__(self, sensors: List[Sensor] = None, actuators: Dict[str, Actuator] = None):
        self.memory = AutonomicMemory()
        self.cortex = RuleBasedCortex(self.memory)
        self.correlation_engine = CrossCorrelationEngine(self.memory)
        self.governor = SafetyGovernor(self.memory)

        # Immune system
        self._reflex_arc = ReflexArc()
        self._disk_pressure = DiskPressureImmunity()

        self.sensors = sensors or []
        self.sensors.append(LidSensor())
        # 2026-12-16 diskfix: wire DiskPressureSensor on root filesystem -> clean_disk
        from yp_autonomic.sensors.disk_pressure import DiskPressureSensor
        self.sensors.append(DiskPressureSensor(path="/"))
        self.actuators = actuators or {}
        self.actuators["thermal_sleep"] = self._thermal_sleep
        self.actuators["release_memory"] = ReleaseMemoryActuator()
        self.actuators["cool"] = CoolActuator()
        self.actuators["clean_disk"] = CleanDiskActuator()
        self.enterprise = EnterpriseSoakController(self)
        self.holographic_memory = HolographicMemory()
        self.semantic_memory = SemanticMemory()  # wire-1: library context for every finding
        # HOLOGRAPHIC INJECTION: load all paper hashes into cascade
        if os.environ.get("YP_HOLO_BOOT_INJECT", "0") != "1":
            logger.info("[Holo] Boot 1.27M-hash injection DISABLED by default (YP_HOLO_BOOT_INJECT=0; 11.7% R@10 audit + 5-min boot waste)")
        elif self.holographic_memory._active and self.holographic_memory._ptr:
            try:
                import numpy as np
                from pathlib import Path
                hashes = np.load(Path.home() / "yellow_phoenix" / "data" / "itq_hashes_1m.npy").astype(np.uint8)
                logger.info(f"[Holo] Injecting {len(hashes)} hashes...")
                for i, h in enumerate(hashes):
                    self.holographic_memory._lib.yp_holo_cascade_insert_mirror(
                        self.holographic_memory._ptr, i,
                        h.ctypes.data_as(self.holographic_memory._lib.yp_holo_cascade_insert_mirror.argtypes[2]), 64
                    )
                    if i % 10000 == 0:
                        logger.info(f"[Holo] {i}/{len(hashes)}")
                self.holographic_memory._lib.yp_holo_cascade_auto_tune_all(self.holographic_memory._ptr)
                logger.info("[Holo] Cascade tuned")
            except Exception as e:
                logger.warning(f"[Holo] Injection failed: {e}")

        self.sandbox = SelfModificationSandbox(project_root=str(BASE_DIR))
        self.event_sensors: list = []

        # Phase 5: wire event-driven sensors
        try:
            from yp_autonomic.sensors.event_driven import FileSystemSensor
            proposals_dir = BASE_DIR / "data" / "rewire_proposals"
            proposals_dir.mkdir(parents=True, exist_ok=True)
            self.register_event_sensor(FileSystemSensor(str(proposals_dir), cooldown_sec=5.0))
        except Exception as e:
            logger.warning(f"[Phase5] Could not register filesystem event sensor: {e}")

        # fluid-5 (2026-12-03): feel WAL bloat and organ failures the moment
        # they happen — the poll sweeps keep their cadence as the backstop.
        try:
            from yp_autonomic.sensors.event_driven import WalWatchSensor, FailedUnitsSensor
            self.register_event_sensor(
                WalWatchSensor(str(BASE_DIR / "data" / "yp_autonomic.db")))
            self.register_event_sensor(FailedUnitsSensor())
            # 2026-12-14 enterprise: watch transient campaign workers (camp-*) too
            self.register_event_sensor(FailedUnitsSensor(pattern="camp-*"))
        except Exception as e:
            logger.warning(f"[Phase5] Could not register fluid-5 event sensors: {e}")

        self.court = Court(self.enterprise)
        self.causal = DynamicCausalEngine()
        self.predictor = CausalPredictivePreemption(self.causal, self.enterprise)
        if os.environ.get("YP_CAUSAL_PERSIST", "1") == "1":
            try:
                from yp_autonomic import predictor_persist as _pp
                _loaded = _pp.load_web(self.causal, self.predictor)
                if _loaded.get("loaded"):
                    logger.info(f"[CausalPersist] boot loaded {_loaded.get('links', 0)} links (+{_loaded.get('history_added', 0)} preempt history)")
            except Exception as _pe:
                logger.warning(f"[CausalPersist] boot load skipped: {_pe}")

        self._last_sensor_run: Dict[str, float] = {}
        self._shutdown_event = threading.Event()
        self.running = False
        self.paused = False
        self.sleep_interval = 10.0
        self._cycle_count = 0
        self._boot_time = 0.0

        self._sleep_multiplier = 1.0
        self._skip_sensor_cycles = 0
        self._disabled_sensors: set = set()
        self._original_intervals: Dict[str, int] = {}
        # 2026-12-17 anti-spam (user "go on 1-3"): (action, target) -> (reason_class, next_allowed_ts, strikes)
        self._refusal_backoff: Dict[tuple, tuple] = {}
        # 2026-12-18 Wave 3A: 5-min (sensor, category) evidence cache shared by all 3 Court doors
        self._enrich_cache: Dict[tuple, tuple] = {}

        self._write_pid()

    def _enrich_finding(self, finding: dict) -> dict:
        """Wave 3A: one cached evidence pipeline for all 3 Court doors (sensor, event, preemption).
        Soft 20ms cold budget; 5-min (sensor, category) cache keeps warm overhead <5ms."""
        if not isinstance(finding, dict):
            return finding
        sensor = str(finding.get("sensor", "unknown"))
        category = str(finding.get("category", "unknown"))
        key = (sensor, category)
        now = time.monotonic()
        out = dict(finding)
        hit = self._enrich_cache.get(key)
        if hit and now - hit[0] < 300.0:
            for k, v in hit[1].items():
                out.setdefault(k, v)
        else:
            t0 = time.monotonic()
            if hasattr(self, "holographic_memory") and self.holographic_memory:
                try:
                    h = self.holographic_memory.enrich(dict(out))
                    for k in ("holographic_context", "holographic_resonance"):
                        if h.get(k):
                            out[k] = h[k]
                except Exception:
                    pass
            if hasattr(self, "semantic_memory") and self.semantic_memory:
                if time.monotonic() - t0 <= 0.020:
                    try:
                        s = self.semantic_memory.enrich(out)
                        if s.get("rag_context"):
                            out["rag_context"] = s["rag_context"]
                            out["rag_latency_ms"] = s.get("rag_latency_ms", 0)
                    except Exception as _se:
                        logger.debug(f"semantic enrich skipped: {_se}")
                else:
                    logger.debug("[Wave3A] 20ms enrich budget reached before semantic RAG")
            if len(self._enrich_cache) >= 256:
                oldest = min(self._enrich_cache, key=lambda k: self._enrich_cache[k][0])
                self._enrich_cache.pop(oldest, None)
            self._enrich_cache[key] = (now, {
                k: out[k] for k in ("rag_context", "rag_latency_ms", "holographic_context", "holographic_resonance") if k in out
            })
        if hasattr(self, "causal") and self.causal and not out.get("causal_chain"):
            try:
                out["causal_chain"] = self.causal.chain(sensor)
            except Exception:
                pass
        return out

    def _write_pid(self):
        try:
            PID_FILE.write_text(str(os.getpid()))
        except Exception as e:
            logger.warning(f"Could not write PID file: {e}")

    def _remove_pid(self):
        try:
            PID_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    def _apply_reflex_state(self):
        """Read and apply reflex state from immune system."""
        state = self._reflex_arc.read_and_clear()
        if not state:
            return
        actions = state.get("actions", {})
        reflex_name = state.get("reflex", "unknown")

        skip = actions.get("skip_cycles", 0)
        if skip > 0:
            self._skip_sensor_cycles = skip
            logger.warning(f"Reflex '{reflex_name}': skipping {skip} sensor cycles")

        multiplier = actions.get("sleep_multiplier", 1.0)
        if multiplier > 1.0:
            self._sleep_multiplier = multiplier
            logger.warning(f"Reflex '{reflex_name}': sleep multiplier = {multiplier}x")

        for sensor_name in actions.get("disable_sensors", []):
            self._disable_sensor(sensor_name)

        if actions.get("force_gc"):
            gc.collect()
            logger.info("Reflex: forced garbage collection")


    def _disable_sensor(self, sensor_name: str):
        self._disabled_sensors.add(sensor_name)
        for sensor in self.sensors:
            if sensor.name == sensor_name:
                if sensor.name not in self._original_intervals:
                    self._original_intervals[sensor.name] = sensor.interval_seconds
                sensor.interval_seconds = 86400
                logger.warning(f"Reflex: disabled sensor '{sensor_name}'")

    def _restore_sensor_intervals(self):
        """Restore original intervals when reflex/preemption clears."""
        for sensor in self.sensors:
            if sensor.name in self._original_intervals and sensor.name not in self._disabled_sensors:
                sensor.interval_seconds = self._original_intervals[sensor.name]

    def _thermal_sleep(self, target: str, ctx: dict) -> dict:
        """Actuator: pause/resume soak based on lid state."""
        action_type = ctx.get("action_type", "thermal_sleep")
        if action_type == "thermal_sleep":
            self.paused = True
            self.sleep_interval = 60.0
            logger.warning("THERMAL SLEEP — soak paused, all sensors idle")
            return {"success": True, "message": "Soak paused for thermal protection"}
        elif action_type == "thermal_wake":
            self.paused = False
            self.sleep_interval = 10.0
            logger.info("THERMAL WAKE — soak resumed")
            return {"success": True, "message": "Soak resumed"}
        return {"success": False, "error": f"Unknown thermal action: {action_type}"}

    def _check_lid_closed(self) -> bool:
        """Hard override — check lid directly without sensor pipeline."""
        try:
            result = subprocess.run(
                ["ioreg", "-r", "-k", "AppleClamshellState"],
                capture_output=True, text=True, timeout=5
            )
            return "AppleClamshellState = Yes" in result.stdout
        except Exception:
            return False

    def _sensor_cycle(self):
        now = time.time()

        # Update causal link scores from recent events before this cycle's decisions
        if hasattr(self, "causal") and self.causal:
            self.causal.update()

        # Query-aware throttling: skip non-critical sensors under load
        throttle_config = BASE_DIR / "data" / "soak_throttle.json"
        throttled_sensors = set()
        if throttle_config.exists():
            try:
                cfg = json.loads(throttle_config.read_text())
                window = cfg.get("window_seconds", 60)
                if now - cfg.get("throttled_at", 0) < window:
                    throttled_sensors = set(cfg.get("intervals", {}).keys())
                    logger.debug(f"Soak throttled, skipping: {throttled_sensors}")
            except Exception:
                pass

        # ── PHASE 1: PREDICTIVE PREEMPTION ──
        try:
            for sensor in self.sensors:
                try:
                    raw = sensor.sense()
                    if isinstance(raw, list):
                        for r in raw:
                            self.predictor.ingest(sensor.name, r)
                    elif isinstance(raw, dict):
                        self.predictor.ingest(sensor.name, raw)
                except Exception:
                    pass

            if hasattr(self, "predictor") and self.predictor:
                for p in self.predictor.predict():
                    logger.info(f"[PREEMPT] {p['reason']} -> {p['type']} on {p['target']}")
                    from yp_autonomic.cortex.decision import Decision
                    _cat = p.get("category") or p["reading"].get("category") or "preempt"
                    _sev = p["reading"].get("severity", "HIGH")
                    # Wave 2B: record/reuse a real (24h-deduplicated) event so actions join
                    # to their true sensor:category instead of event_id=0 -> unknown:unknown.
                    _pfinding = self._enrich_finding({
                        "type": f"preempt:{p['type']}:{p['target']}",
                        "target": p["target"],
                        "sensor": p["source_sensor"],
                        "category": _cat,
                        "severity": _sev,
                        "message": p["reason"],
                    })
                    _ev_id = 0
                    try:
                        _ev_id = self.memory.record_event(AutonomicEvent(
                            sensor=p["source_sensor"],
                            severity=_sev,
                            category=_cat,
                            finding=_pfinding,
                        ))
                    except Exception as _ee:
                        logger.debug(f"[PREEMPT] event log skipped: {_ee}")
                    dummy = Decision(
                        event_id=_ev_id,
                        action_type=p["type"],
                        target=p["target"],
                        reasoning=p["reason"],
                        approved_by="auto",
                        auto_execute=True,
                        context={
                            "severity": _sev,
                            "category": _cat,
                            "preempt": True,
                            "confidence": p["confidence"],
                            "rag_context": _pfinding.get("rag_context", ""),
                            "holographic_context": _pfinding.get("holographic_context", ""),
                            "sensor": p["source_sensor"],
                            "causal_chain": _pfinding.get("causal_chain", []),
                        },
                        validation_passed=False,
                        causal_chain=[],
                    )
                    self._execute_decision(dummy)
        except Exception as e:
            logger.warning(f"Predictive preemption error: {e}")

        for sensor in self.sensors:
            if not self._should_run_sensor(sensor.name):
                continue
            if sensor.name in self._disabled_sensors:
                continue
            if sensor.name in throttled_sensors:
                continue
            last = self._last_sensor_run.get(sensor.name, 0)
            if now - last >= sensor.interval_seconds:
                self._last_sensor_run[sensor.name] = now
                t0 = time.time()
                try:
                    self._run_sensor(sensor)
                    cost_ms = (time.time() - t0) * 1000
                    # Record run stats for enterprise scoring
                    self.enterprise.sensor_gate(sensor.name, cost_ms, found=False)
                except Exception:
                    self.enterprise.record_sensor_failure(sensor.name)
                    raise

    def _run_sensor(self, sensor: Sensor):
        logger.debug(f"Running sensor: {sensor.name}")
        try:
            findings = sensor.sense()
        except Exception as e:
            logger.error(f"Sensor {sensor.name} failed: {e}")
            return


        current_types = {f.get("type", "") for f in (findings or [])}
        if not findings:
            resolved = self.memory.resolve_cleared_sensor_events(sensor.name, set())
            if resolved:
                logger.info(f"Sensor '{sensor.name}': {resolved} issue(s) cleared")
            return

        resolved = self.memory.resolve_cleared_sensor_events(sensor.name, current_types)
        if resolved:
            logger.info(f"Sensor '{sensor.name}': {resolved} issue(s) cleared")

        resolved = self.memory.resolve_severity_changed_events(sensor.name, findings)
        if resolved:
            logger.info(f"Sensor '{sensor.name}': {resolved} issue(s) severity-changed")

        total = len(findings)

        if total > self._MAX_TOTAL_FINDINGS_PER_SENSOR:
            logger.warning(f"Sensor '{sensor.name}' emitted {total} findings — capped to {self._MAX_TOTAL_FINDINGS_PER_SENSOR}")
            findings.sort(key=lambda f: self._SEVERITY_ORDER.get(f.get("severity", "LOW"), 4))
            findings = findings[:self._MAX_TOTAL_FINDINGS_PER_SENSOR]
            total = len(findings)
            trunc_key = f"_trunc_count:{sensor.name}"
            trunc_count = getattr(self, trunc_key, 0) + 1
            setattr(self, trunc_key, trunc_count)
            if trunc_count >= 3:
                sensor.interval_seconds = min(sensor.interval_seconds * 2, 3600)
                logger.warning(f"Sensor '{sensor.name}' flooded {trunc_count}x — interval now {sensor.interval_seconds}s")
                setattr(self, trunc_key, 0)
        else:
            setattr(self, f"_trunc_count:{sensor.name}", 0)

        by_sev = {}
        for f in findings:
            by_sev.setdefault(f.get("severity", "LOW"), []).append(f)
        throttled = []
        dropped = {}
        for sev in sorted(by_sev, key=lambda s: self._SEVERITY_ORDER.get(s, 4)):
            cap = self._SEVERITY_CAP.get(sev)
            batch = by_sev[sev]
            if cap is not None and len(batch) > cap:
                dropped[sev] = len(batch) - cap
                throttled.extend(batch[:cap])
            else:
                throttled.extend(batch)
        if dropped:
            logger.warning(f"Sensor '{sensor.name}' throttled: dropped {dropped}")

        for finding in throttled:
            finding["sensor"] = sensor.name
            finding = self._enrich_finding(finding)
            event = AutonomicEvent(
                sensor=sensor.name,
                severity=finding.get("severity", "LOW"),
                category=finding.get("category", "unknown"),
                finding=finding,
            )
            event_id = self.memory.record_event(event)
            if hasattr(self, "causal") and self.causal:
                self.causal.ingest(event.to_dict())

            correlations = self.correlation_engine.analyze(finding, event_id)
            if correlations:
                enriched = self.correlation_engine.apply_correlation(finding, correlations)
                best = max(correlations, key=lambda c: c.confidence)
                logger.info(f"  🔗 Correlation: {best.correlation_type} (conf={best.confidence:.0%})")
                finding = enriched

            decision = self.cortex.decide(event_id, finding)

            logger.info(
                f"  [{finding.get('severity')}] {finding.get('type')} → "
                f"action={decision.action_type} approved_by={decision.approved_by} auto_exec={decision.auto_execute}"
            )

            if decision.auto_execute and decision.approved_by in ("auto", "operator"):
                self._execute_decision(decision)
            elif decision.approved_by in ("human", "admin", "denied"):
                logger.warning(f"  ⚠️ ESCALATED: {decision.reasoning}")

        self._emergency_check(throttled)

    def _emergency_check(self, findings: List[Dict]):
        criticals = [f for f in findings if f.get("severity") == "CRITICAL"]
        if len(criticals) >= 3:
            sensors = {f.get("sensor") for f in criticals}
            if len(sensors) >= 2:
                logger.critical("🚨 EMERGENCY: Multiple critical findings detected!")
                try:
                    if "process" in self.actuators:
                        self.actuators["process"].execute("halt_ingestion", {"action_type": "halt_ingestion"})
                except Exception as e:
                    logger.error(f"Emergency halt failed: {e}")

    @staticmethod
    def _refusal_class(reason: str) -> str:
        r = (reason or "").lower()
        for tag in ("circuit", "repeat_breaker", "governor veto", "governor escalation",
                    "court", "rbac", "meta-review", "sandbox rejected"):
            if tag in r:
                return tag
        return r[:60]

    def _in_refusal_backoff(self, action_type: str, target: str) -> bool:
        ent = self._refusal_backoff.get((action_type, target))
        return bool(ent and time.time() < ent[1])

    def _note_refusal(self, action_type: str, target: str, reason: str):
        key = (action_type, target)
        sig = self._refusal_class(reason)
        prev = self._refusal_backoff.get(key)
        strikes = (prev[2] + 1) if (prev and prev[0] == sig) else 1
        delay = min(600.0 * (2 ** min(strikes - 1, 4)), 7200.0)  # 10m -> 20m -> 40m -> 80m -> cap 2h
        self._refusal_backoff[key] = (sig, time.time() + delay, strikes)

    def _clear_refusal(self, action_type: str, target: str):
        self._refusal_backoff.pop((action_type, target), None)

    @staticmethod
    def _is_valid_restart_target(target: str) -> bool:
        # Mirrors actuators/process.py Fix A guard: never restart sensor/no-op names.
        return (
            target in ("flask_api:5001", "api_down", "api_unresponsive", "yp-portal", "yp-portal.service", "yp_engine")
            or (isinstance(target, str) and target.startswith("yp-") and target.endswith(".service"))
        )

    def _record_brake(self, ctx: dict, action_type: str, target: str):
        """Wave 2D: a gate refusal is BRAKE_BLOCKED (immune system working), never EXECUTED_FAIL."""
        if isinstance(ctx, dict) and ctx.get("preempt") and getattr(self, "predictor", None):
            self.predictor.record(
                {"type": action_type, "target": target, "sensor": ctx.get("sensor", "unknown")},
                False, outcome="BRAKE_BLOCKED",
            )

    def _execute_decision(self, decision):
        action_type = decision.action_type
        target = decision.target

        # 2026-12-17 anti-spam: downgrade restart on sensor/non-service names BEFORE they poison
        # the restart/<sensor> circuit breaker (restart/database_health hit 971 circuit-blocks in 7d).
        if action_type == "restart" and not self._is_valid_restart_target(target):
            logger.info(f"[GUARD] restart on non-service target '{target}' downgraded to notify")
            action_type = "notify"
            decision.action_type = "notify"

        # Suppress identical refused action/target during backoff WITHOUT writing another failed
        # row into `actions` (which was re-feeding the 10/h circuit breaker + repeat_breaker every 10s).
        # `notify` is keyed per source sensor and CRITICAL alerts always bypass backoff.
        _ctx = decision.context if isinstance(getattr(decision, "context", None), dict) else {}
        _bkey_target = f"{target}:{_ctx.get('sensor', '')}" if action_type == "notify" else target
        if (action_type != "none" and _ctx.get("severity") != "CRITICAL"
                and self._in_refusal_backoff(action_type, _bkey_target)):
            logger.debug(f"[BACKOFF] Skipping refused {action_type} on {_bkey_target} (cooldown active)")
            return

        # fluid-0b: global storm ceiling before anything else (notify/none exempt —
        # the operator alert channel must survive a storm; per-target breaker caps it)
        if action_type not in ("none", "notify"):
            g_ok, g_reason = self.memory.circuit_breaker.global_can_execute()
            if not g_ok:
                logger.warning(f"🌊 GLOBAL CIRCUIT: {g_reason} — refusing {action_type} on {target}")
                self._note_refusal(action_type, _bkey_target, g_reason)
                self.memory.record_action(decision.event_id, action_type, target, "denied", False, g_reason)
                self._record_brake(_ctx, action_type, target)
                return

        finding = decision.context if hasattr(decision, "context") else {}
        gov = self.governor.govern_decision(action_type, target, finding)
        if gov.verdict == "veto":
            logger.warning(f"🔮 Governor VETOED {action_type} on {target}: {gov.reasoning}")
            self._note_refusal(action_type, _bkey_target, f"Governor veto: {gov.reasoning}")
            self.memory.record_action(decision.event_id, action_type, target, "denied", False, f"Governor veto: {gov.reasoning}")
            self._record_brake(_ctx, action_type, target)
            return
        elif gov.verdict == "escalate":
            logger.warning(f"🔮 Governor ESCALATED {action_type} on {target}: {gov.reasoning}")
            self._note_refusal(action_type, _bkey_target, f"Governor escalation: {gov.reasoning}")
            self.memory.record_action(decision.event_id, action_type, target, "human", False, f"Governor escalation: {gov.reasoning}")
            self._record_brake(_ctx, action_type, target)
            return

        if action_type not in ("none", "notify"):
            allowed, review = meta_review_decision(action_type, target, decision.reasoning)
            if not allowed:
                self._note_refusal(action_type, _bkey_target, "Blocked by meta-review")
                self.memory.record_action(decision.event_id, action_type, target, "denied", False, "Blocked by meta-review")
                self._record_brake(_ctx, action_type, target)
                return
            if review.get("findings"):
                decision.context = dict(decision.context)
                decision.context["meta_review"] = review

        # ── SELF-MODIFICATION SANDBOX GATE ──
        # 2026-12-01 learned avoidance (user word "fix all"): consult the librarian
        # before spending a hand - patterns with >=20 tries and <10% success are skipped.
        try:
            with self.memory._get_conn() as _c:
                _ev = _c.execute("SELECT sensor, category FROM events WHERE id=?",
                                 (getattr(decision, "event_id", None),)).fetchone()
            _sen = _ev[0] if _ev else _ctx.get("sensor")
            _cat = _ev[1] if _ev else _ctx.get("category", "preempt")
            if _sen:
                _lrn = self.memory.get_learning(_sen, _cat, action_type)
                if _lrn and (_lrn.get("attempts") or 0) >= 20 and (_lrn.get("success_rate") or 0) < 0.1:
                    logger.info(f"  \u292b learned avoidance: {action_type} on {_sen} "
                                f"(success {_lrn['success_rate']:.0%} over {_lrn['attempts']} tries)")
                    self.memory.record_action(getattr(decision, "event_id", 0), action_type,
                                              target, "learned_skip", True, "learned avoidance")
                    self._record_brake(_ctx, action_type, target)
                    return
        except Exception:
            pass
        if action_type in ("auto_rewire", "auto_remediate_patch"):
            sandbox_files = decision.context.get("sandbox_files") if isinstance(decision.context, dict) else None
            if isinstance(sandbox_files, list):
                sandbox_files = {f: open(f).read() for f in sandbox_files if os.path.exists(f)}
            elif sandbox_files is None:
                sandbox_files = {}
            if sandbox_files:
                sandbox_result = self.sandbox.propose(
                    change_id=f"{action_type}_{int(time.time())}",
                    description=decision.reasoning or f"Sandboxed {action_type}",
                    files=sandbox_files,
                )
                if not sandbox_result.get("success"):
                    logger.warning(f"[SANDBOX] Blocked {action_type}: {sandbox_result.get('error')}")
                    self._note_refusal(action_type, _bkey_target, f"Sandbox rejected: {sandbox_result.get('error')}")
                    self.memory.record_action(
                        decision.event_id, action_type, target, decision.approved_by, False,
                        f"Sandbox rejected: {sandbox_result.get('error')}",
                    )
                    return
                decision.context = dict(decision.context)
                decision.context["sandbox_result"] = sandbox_result

        ACTION_TO_ACTUATOR = {
            "kill": "process",
            "restart": "process",
            "clean": "process",
            "halt_ingestion": "process",
            "notify": "notify",
            "rebuild_hnsw": "rebuild_hnsw",
            "throttle": "throttle",
            "heal": "database",
            "consolidate": "database",
            "retrain_model": "model",
            "create_experiment": "experiment",
            "auto_remediate_patch": "process",
            "auto_rewire": "auto_rewire",
            "restart_bridge": "process",
            "repair_schema": "database",
            "thermal_sleep": "thermal_sleep",
            "release_memory": "release_memory",
            "cool": "cool",
            "clean_disk": "clean_disk",
            "thermal_wake": "thermal_sleep",
            "none": None,
        }

        actuator_key = ACTION_TO_ACTUATOR.get(action_type)
        if actuator_key is None:
            if action_type != "none":
                logger.warning(f"No actuator mapping for action_type={action_type}")
            return

        actuator = self.actuators.get(actuator_key)
        if not actuator:
            logger.warning(f"Actuator '{actuator_key}' not found")
            return

        can_run, cb_reason = self.memory.circuit_breaker.can_execute(action_type, target)
        if not can_run:
            logger.warning(f"Circuit breaker blocked {action_type}/{target}: {cb_reason}")
            self._note_refusal(action_type, _bkey_target, cb_reason)
            self.memory.record_action(decision.event_id, action_type, target, decision.approved_by, False, cb_reason)
            self._record_brake(_ctx, action_type, target)
            return

        # ── COURT VALIDATION GATE ──
        if hasattr(self, 'court') and self.court:
            verdict = self.court.validate(decision)
            if not verdict.passed:
                logger.warning(f"  ⚖ COURT BLOCKED: {verdict.reason}")
                self._note_refusal(action_type, _bkey_target, verdict.reason)
                self.memory.record_action(
                    decision.event_id, action_type, target, "denied", False, verdict.reason
                )
                self._record_brake(_ctx, action_type, target)
                return

        result = None
        exec_error = None
        try:
            ctx = dict(decision.context)
            ctx["action_type"] = action_type
            result = actuator.execute(target, ctx)
            success = result.get("success", False)
            decision.validation_passed = True
            self.memory.record_action(
                decision.event_id, action_type, target, decision.approved_by, success,
                result.get("error", ""),
            )
            if success:
                self._clear_refusal(action_type, _bkey_target)
                logger.info(f"  ✓ Actuator {actuator_key} succeeded: {result.get('message', '')}")
            else:
                self._note_refusal(action_type, _bkey_target, result.get("error", ""))
                logger.warning(f"  ✗ Actuator {actuator_key} failed: {result.get('error', '')}")
        except Exception as e:
            exec_error = e
            logger.error(f"Actuator {actuator_key} raised exception: {e}")
            self._note_refusal(action_type, _bkey_target, str(e))
            self.memory.record_action(decision.event_id, action_type, target, decision.approved_by, False, str(e))

        # ── FEEDBACK LOOP: grade the action and update sensor scores ──
        try:
            fb_result = result if result is not None else {"success": False, "error": str(exec_error) if exec_error else "unknown"}
            action_for_grade = {
                "type": action_type,
                "target": target,
                "sensor": decision.context.get("sensor", "unknown"),
            }
            grade = grade_action(action_for_grade, fb_result)
            if not fb_result.get("success", False):
                # Wave 2D: an executed-and-failed action is EXECUTED_FAIL, never an 'A'.
                grade = "F"
            sensor_name = decision.context.get("sensor", "unknown")
            if _ctx.get("preempt") and hasattr(self, "predictor") and self.predictor:
                self.predictor.record(
                    {"type": action_type, "target": target, "sensor": sensor_name},
                    bool(fb_result.get("success", False)),
                    outcome="VERIFIED_OK" if fb_result.get("success", False) else "EXECUTED_FAIL",
                )
            if hasattr(self, "enterprise") and self.enterprise:
                self.enterprise.update_sensor_score(sensor_name, grade)
                if grade in ("D", "F"):
                    self.enterprise.record_sensor_failure(sensor_name)
                self.enterprise._audit({
                    "type": "meta_review_grade",
                    "sensor": sensor_name,
                    "grade": grade,
                    "action": action_type,
                })
        except Exception as e:
            logger.warning(f"[FEEDBACK] Grading error: {e}")

    # ═══════════════════════════════════════════════════════════════════════
    # INTELLIGENT SOAK — janitor + smart sleep + sensor diet
    # ═══════════════════════════════════════════════════════════════════════

    def register_event_sensor(self, sensor: EventDrivenSensor):
        """Register an event-driven sensor that triggers via callback."""
        sensor.register(self._on_sensor_event)
        sensor.start()
        self.event_sensors.append(sensor)
        logger.info(f"Registered event sensor {sensor.name}")

    def _on_sensor_event(self, sensor_name: str, finding: dict):
        """Process a finding from an event-driven sensor."""
        finding["sensor"] = sensor_name
        finding = self._enrich_finding(finding)
        event = AutonomicEvent(
            sensor=sensor_name,
            severity=finding.get("severity", "LOW"),
            category=finding.get("category", "unknown"),
            finding=finding,
        )
        event_id = self.memory.record_event(event)
        if hasattr(self, "causal") and self.causal:
            self.causal.ingest({
                "sensor": sensor_name,
                "severity": finding.get("severity", "LOW"),
            })
        correlations = self.correlation_engine.analyze(finding, event_id)
        if correlations:
            finding = self.correlation_engine.apply_correlation(finding, correlations)
            best = max(correlations, key=lambda c: c.confidence)
            logger.info(f"  🔗 Correlation: {best.correlation_type} (conf={best.confidence:.0%})")
        decision = self.cortex.decide(event_id, finding)
        self._execute_decision(decision)

    def stop_event_sensors(self):
        """Gracefully stop all event-driven sensors."""
        for sensor in getattr(self, "event_sensors", []):
            sensor.stop()

    def _event_janitor(self):
        """Archive stale open events so the soak doesn't drown in paper."""
        try:
            events = self.memory.get_open_events(limit=200)
            if not events:
                return
            now = time.time()
            to_archive = []
            for ev in events:
                # SQLite stores 'timestamp' as ISO string; convert to epoch.
                ts_str = ev.get("timestamp", "")
                try:
                    created_at = datetime.fromisoformat(ts_str).timestamp()
                except Exception:
                    created_at = now
                age = now - created_at
                resolved_at_str = ev.get("resolved_at")
                resolved_at = None
                if resolved_at_str:
                    try:
                        resolved_at = datetime.fromisoformat(resolved_at_str).timestamp()
                    except Exception:
                        pass
                severity = ev.get("severity", "LOW")

                # Bin rules:
                #  - Resolved longer than 5 minutes ago
                #  - LOW/MEDIUM older than 30 minutes
                #  - ANY event older than 1 hour
                if resolved_at and (now - resolved_at) > 300:
                    to_archive.append(ev)
                elif severity in ("LOW", "MEDIUM") and age > 1800:
                    to_archive.append(ev)
                elif age > 3600:
                    to_archive.append(ev)

            # Hard cap: only keep the 50 most urgent open events
            if len(events) - len(to_archive) > 50:
                # Re-fetch enough to apply the cap and keep most urgent.
                all_open = self.memory.get_open_events(limit=1000)
                all_open.sort(
                    key=lambda e: (
                        {"CRITICAL": 0, "HIGH": 1, "MEDIUM": 2, "LOW": 3}.get(
                            e.get("severity", "LOW"), 4
                        ),
                        e.get("timestamp", ""),
                    ),
                    reverse=True,
                )
                to_archive_ids = {e["id"] for e in all_open[50:]}
                to_archive = [e for e in events if e["id"] in to_archive_ids]

            if not to_archive:
                return

            archive_file = Path("logs/event_archive.jsonl")
            archive_file.parent.mkdir(parents=True, exist_ok=True)
            archived_ids = []
            with open(archive_file, "a") as af:
                for ev in to_archive:
                    ev["archived_at"] = now
                    af.write(json.dumps(ev) + "\n")
                    archived_ids.append(ev["id"])

            # Resolve archived events in the DB so they stop being open.
            self.memory.resolve_event_ids(archived_ids, resolution="janitor")
            logger.info("[JANITOR] Archived %d old notes", len(to_archive))
        except Exception as e:
            logger.warning("[JANITOR] Could not clean desk: %s", e)

    def _smart_sleep(self, elapsed: float) -> float:
        """Breathe slower when idle, faster when busy."""
        try:
            open_count = len(self.memory.get_open_events(limit=100))
        except Exception:
            open_count = 0

        if open_count == 0:
            base = 60.0
        elif open_count < 5:
            base = 30.0
        else:
            base = 10.0

        return max(2.0, (base - elapsed) * self._sleep_multiplier)

    def _should_run_sensor(self, sensor_name: str) -> bool:
        """Cheap sensors every cycle; expensive ones every 3rd cycle."""
        cheap = {"query_load", "database_health", "service_health"}
        if sensor_name in cheap:
            return True
        return self._cycle_count % 3 == 0

    def run(self):
        self.running = True
        self._boot_time = time.time()
        logger.info("=" * 60)
        logger.info("🧠 YELLOW PHOENIX AUTONOMIC NERVOUS SYSTEM STARTED")
        logger.info("=" * 60)
        logger.info(f"Sensors: {', '.join(s.name for s in self.sensors)}")
        logger.info(f"Actuators: {', '.join(self.actuators.keys())}")

        # Start immune systems
        self._reflex_arc.start()
        self._disk_pressure.start()

        while self.running and not self._shutdown_event.is_set():
            # Power-mode gate: one clean check at cycle entry (PAUSED = cycle does not fire)
            from yp_autonomic.power_mode import autopoiesis_allowed, get_power_mode
            if not autopoiesis_allowed():
                if not getattr(self, '_pause_logged', False):
                    logger.info(f"POWER MODE {get_power_mode().label} — autopoiesis cycle gated")
                    self._pause_logged = True
                time.sleep(10)
                continue
            self._pause_logged = False

            loop_start = time.time()

            # Phase 6 (Build 2): Constitutional Golden Hash tick — fail-soft, observe-only unless Severe (>=3)
            try:
                from yp_autonomic.clockwork_integration import constitutional_tick
                cw = constitutional_tick({
                    "p50_ms": 4.0, "p99_ms": 10.0, "r1": 0.85, "r5": 0.95,
                    "cpu_temp": float(getattr(self, "_last_cpu_temp", 45.0)),
                    "memory_pct": float(getattr(self, "_last_memory_pct", 50.0)),
                    "autopoiesis": 1.0,
                    "git_violations": int(getattr(self, "_git_violations", 0)),
                    "circuit_trips": int(getattr(self, "_circuit_trips", 0)),
                })
                self._last_constitutional = cw
                if int(cw.get("override_level", 0)) >= 3:
                    logger.error(f"[CONSTITUTIONAL] SEVERE override (gear={cw.get('target_gear')}) — holding cycle 60s")
                    self._shutdown_event.wait(timeout=60)
                    self._cycle_count += 1
                    continue
            except Exception as e:
                if not getattr(self, "_cw_warned", False):
                    logger.warning(f"[CONSTITUTIONAL] clockwork inactive (fail-soft): {e}")
                    self._cw_warned = True

            # Phase 1: PredictivePreemption — throttle before query storms hit
            try:
                from yp_autonomic.cortex.preemption import PredictivePreemption
                if not hasattr(self, '_preemption'):
                    self._preemption = PredictivePreemption()
                preemption_advice = self._preemption.check(self.query_rate_history if hasattr(self, 'query_rate_history') else [])
                if preemption_advice.get("throttle"):
                    print(f"[PREEMPT] Query storm predicted — sleeping {preemption_advice.get('sleep_ms', 100)}ms")
                    time.sleep(preemption_advice.get("sleep_ms", 100) / 1000.0)
            except Exception as e:
                print(f"[PREEMPT] Phase 1 inactive: {e}")

            # Phase 5: Event-Driven Sensors + Sandbox
            try:
                from yp_autonomic.cortex.event_sensor import EventDrivenSensor
                from yp_autonomic.cortex.sandbox import SelfModificationSandbox
                if not hasattr(self, '_event_sensor'):
                    # fluid-6: BASE_DIR-relative (was hardcoded Mac paths —
                    # worked on the server only via the /Users/mac symlink)
                    self._event_sensor = EventDrivenSensor(watch_paths=[str(BASE_DIR / "data"), str(BASE_DIR / "logs")])
                if not hasattr(self, '_sandbox'):
                    self._sandbox = SelfModificationSandbox(allowed_modules=["yp_autonomic.sensors", "yp_autonomic.cortex"])

                events = self._event_sensor.poll()
                for evt in events:
                    if evt.get("type") == "file_change" and evt.get("path", "").endswith(".py"):
                        # fluid-6 (2026-12-03): Phase-5 events reach the cortex —
                        # routed through the SAME decide pipeline as every sensor
                        # (was print-only). .py changes only: data/ and logs/
                        # churn constantly; patches are the signal, so this
                        # nerve is quiet by design. A routing failure is logged
                        # once and must never break the main breath.
                        try:
                            self._on_sensor_event("filesystem_watch", {
                                "severity": "LOW",
                                "category": "filesystem",
                                "type": "file_change",
                                "message": f"file_change: {evt.get('path')}",
                                "target": evt.get("path"),
                                "auto_fixable": False,
                                "via": "cortex_event_sensor",
                            })
                        except Exception as route_err:
                            if not getattr(self, "_phase5_route_err_logged", False):
                                self._phase5_route_err_logged = True
                                logger.warning(f"[EVENT] Phase-5 routing failed (logged once): {route_err}")
                        # Sandbox-safe: only allow sensor/cortex patches
                        result = self._sandbox.evaluate(evt)
                        if result.get("approved"):
                            print(f"[SANDBOX] Approved event-driven patch: {evt.get('path')}")
                        else:
                            print(f"[SANDBOX] Rejected unsafe patch: {result.get('reason')}")
            except Exception as e:
                print(f"[EVENT] Phase 5 inactive: {e}")

            # HEALTH SENSOR: Monitor system vitals
            try:
                from yp_autonomic.sensors.health_sensor import HealthSensor
                if not hasattr(self, '_health_sensor'):
                    self._health_sensor = HealthSensor()
                alerts = self._health_sensor.check_thresholds()
                if alerts:
                    logger.warning(f"[HealthSensor] Alerts: {alerts}")
            except Exception:
                pass

            # Immune: heartbeat (always run)
            self._apply_reflex_state()

            # Immune: disk pressure check
            disk_findings = self._disk_pressure.check()
            for finding in disk_findings:
                finding["sensor"] = "disk_pressure"
                finding = self._enrich_finding(finding)
                event = AutonomicEvent(
                    sensor="disk_pressure",
                    severity=finding.get("severity", "LOW"),
                    category=finding.get("category", "unknown"),
                    finding=finding,
                )
                event_id = self.memory.record_event(event)
                decision = self.cortex.decide(event_id, finding)
                if decision.auto_execute:
                    self._execute_decision(decision)

            if self._skip_sensor_cycles > 0:
                self._skip_sensor_cycles -= 1
                logger.info(f"Reflex cooldown: {self._skip_sensor_cycles} cycles remaining")
                self._shutdown_event.wait(timeout=10 * self._sleep_multiplier)
                self._cycle_count += 1
                continue

            # ── THERMAL LID PROTECTION ──
            if self._check_lid_closed():
                if not getattr(self, 'paused', False):
                    logger.warning("HARD THERMAL OVERRIDE — lid closed, forcing pause")
                    self.paused = True
                self._shutdown_event.wait(timeout=60)
                self._cycle_count += 1
                continue
            if getattr(self, 'paused', False):
                logger.info("THERMAL WAKE — lid opened, resuming normal operation")
                self.paused = False

            try:
                self.memory.enforce_event_hard_cap()
                self._event_janitor()

                # ── MUTATOR: generate proposals from fitness history ──
                # 2026-12-17 (user "go on 1-3"): default OFF — Mutator only emits "# TODO" placeholder diffs.
                if os.environ.get("YP_MUTATOR_ENABLED", "0") == "1":
                    try:
                        if not hasattr(self, '_mutator'):
                            self._mutator = Mutator()
                        proposals = self._mutator.generate_proposals()
                        if proposals:
                            print(f"[MUTATOR] Generated {len(proposals)} proposals")
                    except Exception as e:
                        print(f"[MUTATOR] Error: {e}")

                # ── PREDICTOR: anticipatory suggestions ──
                try:
                    if not hasattr(self, '_predictor'):
                        self._predictor = Predictor()
                    # Predictor records are fed by bridge telemetry elsewhere
                except Exception as e:
                    print(f"[PREDICTOR] Error: {e}")

                self._sensor_cycle()
            except Exception as e:
                logger.exception(f"Main loop error: {e}")
                self._shutdown_event.wait(timeout=5)

            self._cycle_count += 1
            if self._cycle_count % 10 == 0:
                self._log_status()

            if self._cycle_count % 8640 == 0:
                try:
                    self.memory.run_daily_maintenance()
                except Exception as e:
                    logger.warning(f"Daily maintenance failed: {e}")
                # wire-8 (2026-12-16): IntelligentLogJanitor — Option-C-safe (rotate/gzip/move ONLY; prune OFF)
                if os.environ.get("YP_LOG_JANITOR", "1") == "1":
                    try:
                        from yp_autonomic.log_janitor import wire_log_janitor
                        smoke_log = BASE_DIR / "logs" / "autopoiesis_smoke.log"
                        if smoke_log.exists():
                            jan = wire_log_janitor(smoke_log, BASE_DIR / "data" / "log_janitor")
                            jan.run_maintenance(self._cycle_count)
                    except Exception as _je:
                        logger.warning(f"[LogJanitor] daily tick failed: {_je}")
                # wire-10 (2026-12-16): VINES governor read-only drift check (--dry-run, notify-only)
                if os.environ.get("YP_VINES_DAILY_CHECK", "1") == "1":
                    try:
                        subprocess.Popen(
                            ["nice", "-n", "19", sys.executable, str(BASE_DIR / "scripts" / "vines_governor.py"),
                             "--queries", "50", "--dry-run"],
                            cwd=str(BASE_DIR),
                            stdout=open(BASE_DIR / "logs" / "vines_daily_check.log", "a"),
                            stderr=subprocess.STDOUT, start_new_session=True)
                    except Exception as _ve:
                        logger.warning(f"[VinesGovernor] daily check launch failed: {_ve}")

                # Fix C (2026-12-17): daily self-code compile/import audit (+ weekly Rust cargo check in isolated sandbox)
                if os.environ.get("YP_SELF_CODE_AUDIT", "1") == "1":
                    try:
                        _audit_args = ["nice", "-n", "19", sys.executable, str(BASE_DIR / "scripts" / "self_code_audit.py")]
                        if (self._cycle_count % (8640 * 7) == 0):
                            _audit_args.append("--with-rust")
                        subprocess.Popen(_audit_args, cwd=str(BASE_DIR),
                                         stdout=open(BASE_DIR / "logs" / "self_code_audit.log", "a"),
                                         stderr=subprocess.STDOUT, start_new_session=True)
                    except Exception as _ae:
                        logger.warning(f"[SelfCodeAudit] launch failed: {_ae}")

            if self._cycle_count % 2160 == 0:
                try:
                    resolved = self.memory.aggressive_auto_resolve()
                    if resolved:
                        logger.info(f"Aggressive auto-resolve: {resolved} events")
                except Exception as e:
                    logger.warning(f"Aggressive auto-resolve failed: {e}")

            if self._cycle_count % 360 == 0:
                try:
                    self.memory.health_check_db_size()
                except Exception as e:
                    logger.warning(f"DB size check failed: {e}")

            if self._cycle_count % 180 == 0 and self._cycle_count > 0 and os.environ.get("YP_CAUSAL_PERSIST", "1") == "1":
                try:
                    from yp_autonomic import predictor_persist as _pp
                    _pp.export_web(self.causal, self.predictor)
                except Exception as _pe:
                    logger.debug(f"[CausalPersist] periodic export skipped: {_pe}")

            if self._cycle_count % 180 == 0 and self._cycle_count > 0:
                try:
                    db_actuator = self.actuators.get("database")
                    if db_actuator and hasattr(db_actuator, "heartbeat"):
                        db_actuator.heartbeat()
                except Exception as e:
                    logger.warning(f"Database actuator heartbeat failed: {e}")

            elapsed = time.time() - loop_start
            try:
                open_count = len(self.memory.get_open_events(limit=100))
            except Exception:
                open_count = 0
            sleep_for = self.enterprise.adaptive_sleep(elapsed, open_count)
            self.enterprise.cycle_end()
            self._shutdown_event.wait(timeout=sleep_for)

            if self._sleep_multiplier > 1.0:
                self._sleep_multiplier = max(1.0, self._sleep_multiplier * 0.95)
                if self._sleep_multiplier == 1.0:
                    self._restore_sensor_intervals()

        self._shutdown()

    def _log_status(self):
        try:
            stats = self.memory.get_stats()
            logger.info(f"Status: cycles={self._cycle_count}, open={stats['open_events']}, critical={stats['critical_open']}, actions={stats['total_actions']}")
        except Exception as e:
            logger.debug(f"Status log failed: {e}")

    def _shutdown(self):
        logger.info("Autonomic agent shutting down...")
        self.stop_event_sensors()
        self._reflex_arc.stop()
        self._disk_pressure.stop()
        self._remove_pid()
        if os.environ.get("YP_CAUSAL_PERSIST", "1") == "1":
            try:
                from yp_autonomic import predictor_persist as _pp
                _pp.export_web(self.causal, self.predictor)
            except Exception as _pe:
                logger.debug(f"[CausalPersist] shutdown export skipped: {_pe}")
        try:
            stats = self.memory.get_stats()
            logger.info(f"Session stats: {stats}")
        except Exception:
            pass
        logger.info("Goodbye.")

    def stop(self):
        logger.info("Stop requested")
        self.running = False
        self.paused = False
        self.sleep_interval = 10.0
        self._shutdown_event.set()

    def status(self) -> Dict[str, Any]:
        return {
            "running": self.running,
            "sensors": [s.name for s in self.sensors],
            "actuators": list(self.actuators.keys()),
            "cycles": self._cycle_count,
            "stats": self.memory.get_stats(),
            "immune": {
                "reflex_triggered": self._reflex_arc.is_triggered(),
                "disabled_sensors": list(self._disabled_sensors),
                "sleep_multiplier": self._sleep_multiplier,
            },
        }
