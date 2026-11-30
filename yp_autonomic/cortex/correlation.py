"""
🔗 Yellow Phoenix Cross-Correlation Engine
Prevents false diagnoses by correlating findings across sensors.
"""
import json
import logging
from typing import Dict, List, Any
from dataclasses import dataclass
from datetime import datetime, timedelta

from yp_autonomic.memory import _get_conn

logger = logging.getLogger("yp.autonomic.cortex.correlation")


@dataclass
class Correlation:
    correlation_type: str
    confidence: float
    primary_event_id: int
    related_event_ids: List[int]
    explanation: str
    recommended_action: str


class CrossCorrelationEngine:
    """Analyzes patterns across sensor findings."""

    _CAUSAL_CHAINS = {
        ("resource_pressure", "memory_critical"): [
            ("service_health", "api_down"),
            ("service_health", "api_unresponsive"),
        ],
        ("database_health", "wal_bloat"): [
            ("resource_pressure", "disk_pressure"),
            ("resource_pressure", "disk_critical"),
        ],
        ("encoder_drift", "hash_quality_drop"): [
            ("improvement", "cascade_miss_pattern"),
            ("improvement", "threshold_drift"),
        ],
    }

    def __init__(self, memory):
        self.memory = memory

    def analyze(self, new_finding: Dict[str, Any], new_event_id: int) -> List[Correlation]:
        correlations = []
        sensor = new_finding.get("sensor", "unknown")
        ftype = new_finding.get("type", "unknown")
        recent_events = self._get_recent_events(minutes=60)

        correlations.extend(self._check_temporal(sensor, ftype, new_event_id, recent_events))
        correlations.extend(self._check_spatial(new_finding, new_event_id, recent_events))
        correlations.extend(self._check_causal(sensor, ftype, new_event_id, recent_events))
        correlations.extend(self._check_escalation(new_finding, new_event_id, recent_events))
        return correlations

    def _get_recent_events(self, minutes: int = 60, max_events: int = 50) -> List[Dict]:
        cutoff = (datetime.now() - timedelta(minutes=minutes)).isoformat()
        with _get_conn() as conn:
            rows = conn.execute(
                "SELECT * FROM events WHERE timestamp > ? AND status = 'open' ORDER BY timestamp DESC LIMIT ?",
                (cutoff, max_events),
            ).fetchall()
        return [dict(r) for r in rows]

    def _check_temporal(self, sensor: str, ftype: str, event_id: int, recent_events: List[Dict]) -> List[Correlation]:
        correlations = []
        cutoff = datetime.now() - timedelta(minutes=5)
        for event in recent_events:
            if event["id"] == event_id:
                continue
            ts = event.get("timestamp", "")
            try:
                event_time = datetime.fromisoformat(ts)
            except Exception:
                continue
            if event_time >= cutoff:
                other_sensor = event.get("sensor", "unknown")
                if other_sensor != sensor:
                    correlations.append(Correlation(
                        correlation_type="temporal",
                        confidence=0.6,
                        primary_event_id=event_id,
                        related_event_ids=[event["id"]],
                        explanation=f"{sensor}/{ftype} occurred within 5 min of {other_sensor} event",
                        recommended_action="merge",
                    ))
        return correlations

    def _check_spatial(self, finding: Dict, event_id: int, recent_events: List[Dict]) -> List[Correlation]:
        correlations = []
        target = finding.get("target") or finding.get("component") or ""
        if not target:
            return correlations
        for event in recent_events:
            if event["id"] == event_id:
                continue
            try:
                other_finding = json.loads(event.get("finding_json", "{}"))
                other_target = other_finding.get("target") or other_finding.get("component") or ""
                if other_target == target:
                    correlations.append(Correlation(
                        correlation_type="spatial",
                        confidence=0.7,
                        primary_event_id=event_id,
                        related_event_ids=[event["id"]],
                        explanation=f"Both events affect same target: {target}",
                        recommended_action="merge",
                    ))
            except Exception:
                pass
        return correlations

    def _check_causal(self, sensor: str, ftype: str, event_id: int, recent_events: List[Dict]) -> List[Correlation]:
        correlations = []
        for (cause_sensor, cause_type), effects in self._CAUSAL_CHAINS.items():
            cause_events = [
                e for e in recent_events
                if e.get("sensor") == cause_sensor
                and json.loads(e.get("finding_json", "{}")).get("type") == cause_type
            ]
            if cause_events and (sensor, ftype) in effects:
                cause = cause_events[0]
                correlations.append(Correlation(
                    correlation_type="causal",
                    confidence=0.75,
                    primary_event_id=cause["id"],
                    related_event_ids=[event_id],
                    explanation=f"{sensor}/{ftype} is a known consequence of {cause_sensor}/{cause_type}. Fix root cause.",
                    recommended_action="reroot_to_cause",
                ))
        return correlations

    def _check_escalation(self, finding: Dict, event_id: int, recent_events: List[Dict]) -> List[Correlation]:
        correlations = []
        target = finding.get("target") or finding.get("component") or ""
        if not target:
            return correlations
        related = []
        for event in recent_events:
            if event["id"] == event_id:
                continue
            try:
                other_finding = json.loads(event.get("finding_json", "{}"))
                other_target = other_finding.get("target") or other_finding.get("component") or ""
                if other_target == target:
                    related.append(event)
            except Exception:
                pass
        unique_sensors = set(e.get("sensor", "?") for e in related)
        if len(unique_sensors) >= 2:
            correlations.append(Correlation(
                correlation_type="escalation",
                confidence=min(0.95, 0.7 + len(unique_sensors) * 0.05),
                primary_event_id=event_id,
                related_event_ids=[e["id"] for e in related[:5]],
                explanation=f"{len(unique_sensors)} sensors report issues for {target}: {', '.join(unique_sensors)}. Systemic failure.",
                recommended_action="escalate_severity",
            ))
        return correlations

    def apply_correlation(self, finding: Dict, correlations: List[Correlation]) -> Dict:
        enriched = dict(finding)
        if correlations:
            best = max(correlations, key=lambda c: c.confidence)
            enriched["correlation"] = {
                "type": best.correlation_type,
                "confidence": best.confidence,
                "explanation": best.explanation,
                "recommended_action": best.recommended_action,
            }
            if best.recommended_action == "reroot_to_cause":
                enriched["root_cause"] = True
        return enriched
