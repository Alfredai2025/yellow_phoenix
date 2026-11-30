# Yellow Phoenix — Port Module 8: safety_guardian.py

Read this file:
~/Desktop/Phoenix All Folders/Phoenix backup only code backup/phoenix_unified/core/autonomic/sensors/safety_guardian.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/autonomic/safety_guardian.py

Create tests at:
~/yellow_phoenix/tests/test_safety_guardian.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: boundary sensor, anomaly detector, structural monitor, circuit breaker, field perturbation
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Monitor system behavior, detect anomalies, trigger circuit breakers
- Must integrate with: prevention_engine (alert on anomalies), orchestrator (report status), rollback_engine (trigger recovery)
- This is the safety sensor — watching the system watch itself
- Layered monitoring:
  1. Resource boundary: CPU, memory, disk usage thresholds
  2. Behavioral boundary: operation frequency, error rate, pattern deviation
  3. Structural boundary: file integrity, configuration drift, unauthorized modifications

## EXPECTED STRUCTURE

class AnomalyReport:
    """A detected perturbation in the system's operational field."""
    anomaly_id: str
    sensor_type: str  # "resource", "behavioral", "structural"
    severity: str  # "info", "warn", "critical"
    description: str
    timestamp: str
    metrics: dict

class SafetyGuardian:
    """A boundary sensor that monitors the structural integrity of the system
    and triggers circuit breakers when field perturbations exceed safe thresholds."""

    def __init__(self, config: dict, prevention_engine: PreventionEngine,
                 rollback_engine: RollbackEngine):
        ...

    def check_resource_boundaries(self) -> list[AnomalyReport]:
        """Monitor CPU, memory, disk — detect resource exhaustion."""
        ...

    def check_behavioral_boundaries(self, operation_log: list[dict]) -> list[AnomalyReport]:
        """Monitor operation patterns — detect anomalous frequency or error rates."""
        ...

    def check_structural_boundaries(self, file_hashes: dict[str, str]) -> list[AnomalyReport]:
        """Monitor file integrity — detect unauthorized modifications or drift."""
        ...

    def scan(self) -> list[AnomalyReport]:
        """Full boundary scan: run all three checks and return all anomalies."""
        ...

    def trigger_circuit_breaker(self, anomaly: AnomalyReport) -> bool:
        """Open the circuit breaker for critical anomalies — halt operations."""
        ...

## TESTS
- test_resource_boundary_detects_high_cpu: CPU > 90% → critical anomaly
- test_behavioral_boundary_detects_error_burst: 10 errors in 1 minute → warn anomaly
- test_structural_boundary_detects_file_drift: file hash mismatch → critical anomaly
- test_scan_returns_all_anomalies: run all three checks, get combined list
- test_circuit_breaker_triggers_on_critical: critical anomaly → circuit breaker opens

## COMMIT
Message: "feat(autonomic): port safety_guardian sensor from legacy Phoenix"
