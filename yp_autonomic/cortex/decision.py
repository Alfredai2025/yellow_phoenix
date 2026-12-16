"""
🧠 Yellow Phoenix Decision Cortex
Rule-based decision engine with RBAC and learning lookup.
"""
import logging
from typing import Dict, List, Any
from dataclasses import dataclass

from yp_autonomic.memory import rbac_check, AutonomicMemory

logger = logging.getLogger("yp.autonomic.cortex")


@dataclass
class Decision:
    event_id: int
    action_type: str
    target: str
    reasoning: str
    approved_by: str
    auto_execute: bool
    context: Dict[str, Any]
    validation_passed: bool = False
    causal_chain: List[str] = None


class RuleBasedCortex:
    """Fast, deterministic, RBAC-aware decision layer."""

    SENSOR_ACTION_MAP = {
        ("dummy", "dummy_check"): "notify",
        ("system_hygiene", "stale_pid"): "clean",
        ("system_hygiene", "temp_bloat"): "clean",
        ("database_health", "wal_bloat"): "consolidate",
        ("database_health", "corruption"): "heal",
        ("database_health", "db_bloat"): "consolidate",
        ("service_health", "api_down"): "restart",
        ("service_health", "hnsw_corrupt"): "heal",
        ("service_health", "api_unresponsive"): "restart",
        ("resource_pressure", "memory_critical"): "notify",
        ("resource_pressure", "disk_critical"): "clean_disk",
        ("resource_pressure", "disk_pressure"): "clean_disk",
        ("disk_pressure", "disk_critical"): "clean_disk",
        ("disk_pressure", "disk_pressure"): "clean_disk",
        ("memory_leak", "python_rss_high"): "notify",
        ("encoder_drift", "hash_quality_drop"): "retrain_model",
        ("encoder_drift", "embedding_shift"): "notify",
        ("improvement", "cascade_miss_pattern"): "create_experiment",
        ("improvement", "threshold_drift"): "create_experiment",
        ("safety_guardian", "self_mod_auto_approved"): "auto_remediate_patch",
        ("prevention", "event_hard_cap"): "notify",
        ("prevention", "db_size_critical"): "consolidate",
        ("query_load", "high_qps"): "throttle",
        ("database_health", "schema_missing"): "repair_schema",
        ("safety_guardian", "syntax_error"): "notify",
        ("growth", "capability_request"): "create_experiment",
        ("wiring_health", "wiring_degraded"): "restart_bridge",
        ("wiring_health", "wiring_dead"): "notify",
        ("wiring_health", "circuit_open"): "notify",
        ("geometric_health", "hnsw_corrupt"): "heal",
        ("geometric_health", "spectral_drift"): "retrain_model",
        ("geometric_health", "mesh_empty"): "heal",
        ("geometric_health", "mesh_degraded"): "notify",
        ("service_health", "hnsw_stale"): "rebuild_hnsw",
        # fluid-5 (2026-12-03): event-driven failed-organ nerve — surface, never
        # auto-restart (auto-restart loops are the F2 work order's territory)
        ("service_health", "unit_failed"): "notify",
        ("module_discovery", "missing_bridge"): "auto_rewire",
        ("module_discovery", "orphan_module"): "notify",
        ("lid_state", "thermal_closed"): "thermal_sleep",
        ("lid_state", "thermal_open"): "thermal_wake",
    }

    SAFE_AUTO_ACTIONS = {
        ("dummy", "dummy_check", "notify"),
        ("system_hygiene", "stale_pid", "clean"),
        ("system_hygiene", "temp_bloat", "clean"),
        ("database_health", "wal_bloat", "consolidate"),
        ("database_health", "db_bloat", "consolidate"),
        ("database_health", "schema_missing", "repair_schema"),
        ("growth", "capability_request", "create_experiment"),
        ("module_discovery", "missing_bridge", "auto_rewire"),
        ("wiring_health", "wiring_degraded", "restart_bridge"),
        ("service_health", "api_down", "restart"),
        ("service_health", "api_unresponsive", "restart"),
        ("service_health", "hnsw_stale", "rebuild_hnsw"),
        ("query_load", "high_qps", "throttle"),
        ("resource_pressure", "disk_critical", "clean_disk"),
        ("resource_pressure", "disk_pressure", "clean_disk"),
        ("disk_pressure", "disk_critical", "clean_disk"),
        ("disk_pressure", "disk_pressure", "clean_disk"),
    }

    NEVER_AUTO_ACTIONS = {
        ("safety_guardian", "self_mod_auto_approved", "auto_remediate_patch"),
        ("prevention", "db_size_critical", "consolidate"),
    }

    def __init__(self, memory: AutonomicMemory):
        self.memory = memory

    def decide(self, event_id: int, finding: Dict[str, Any]) -> Decision:
        sensor = finding.get("sensor", "unknown")
        ftype = finding.get("type", "unknown")
        severity = finding.get("severity", "LOW")
        auto_fixable = finding.get("auto_fixable", False)

        action = self.SENSOR_ACTION_MAP.get((sensor, ftype), "none")
        target = finding.get("target") or finding.get("component") or ftype

        is_safe = (sensor, ftype, action) in self.SAFE_AUTO_ACTIONS
        is_never = (sensor, ftype, action) in self.NEVER_AUTO_ACTIONS

        if is_never:
            auto_execute = False
            approved_by = "admin"
            reasoning = f"Action '{action}' is in NEVER_AUTO list for {sensor}/{ftype}"
        elif is_safe and auto_fixable:
            auto_execute = True
            approved_by = "auto"
            reasoning = f"Safe auto-action: {action} on {target} ({sensor}/{ftype})"
        else:
            auto_execute = False
            approved_by = "operator" if severity in ("HIGH", "CRITICAL") else "auto"
            reasoning = f"Escalated: {action} on {target} requires approval (severity={severity}, auto_fixable={auto_fixable})"

        rbac_ok, rbac_reason = rbac_check(action, approved_by)
        if not rbac_ok:
            if approved_by == "auto":
                approved_by = "operator"
            elif approved_by == "operator":
                approved_by = "admin"
            else:
                approved_by = "denied"
            auto_execute = False
            reasoning += f" [RBAC: {rbac_reason}]"
            rbac_ok, _ = rbac_check(action, approved_by)

        return Decision(
            event_id=event_id,
            action_type=action,
            target=target,
            reasoning=reasoning,
            approved_by=approved_by,
            auto_execute=auto_execute and rbac_ok,
            context=dict(finding),
        )
