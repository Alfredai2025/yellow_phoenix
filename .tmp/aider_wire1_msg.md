# Yellow Phoenix — Integration Wire 1: Orchestrator Health Loop

Modify `python/core/orchestrator.py` to integrate with real `SafetyGuardian` and `PreventionEngine` instances.

## Current state
Orchestrator.health_check() likely returns a static dict. It needs to query live sensors.

## Changes needed

1. In `Orchestrator.__init__`, instantiate real sensors:
```python
from python.security.prevention_engine import PreventionEngine
from python.core.autonomic.safety_guardian import SafetyGuardian

self.prevention = PreventionEngine(config.get("prevention", {}))
self.guardian = SafetyGuardian(
    config.get("safety", {}),
    prevention_engine=self.prevention,
    rollback_engine=self.rollback
)
```

2. In `Orchestrator.health_check()`:
```python
def health_check(self) -> dict:
    """Query all boundary sensors and report structural integrity."""
    anomalies = self.guardian.scan()
    prevention_status = self.prevention.prevent({"operation": "health_check"})
    
    return {
        "status": "critical" if any(a.severity == "critical" for a in anomalies) else "healthy",
        "anomalies": len(anomalies),
        "anomaly_details": [{"id": a.anomaly_id, "type": a.sensor_type, "severity": a.severity} for a in anomalies],
        "prevention": prevention_status[0],
        "subsystems": {
            "rollback": len(self.rollback.list_safe_points()) if self.rollback else 0,
            "patch_validator": "active" if self.patch_validator else "missing",
            "prevention_engine": "active",
            "safety_guardian": "active",
        }
    }
```

3. In `Orchestrator.run_main_loop()`, add periodic health check:
```python
def run_main_loop(self, interval_seconds: float = 5.0) -> None:
    """Run the control loop, checking health every N seconds."""
    while self.running:
        # ... existing event processing ...
        
        # Periodic boundary scan
        health = self.health_check()
        if health["status"] == "critical":
            self._enter_safe_mode(health["anomaly_details"])
            break  # Stop the loop on critical
        
        time.sleep(interval_seconds)
```

4. Add `_enter_safe_mode()`:
```python
def _enter_safe_mode(self, anomalies: list[dict]) -> None:
    """Open all circuit breakers and halt operations."""
    self.running = False
    # Create emergency safe point
    if self.rollback:
        self.rollback.create_safe_point({"reason": "critical_anomaly", "anomalies": anomalies}, "emergency")
    # Log critical state
    logger.critical("ENTERED SAFE MODE: %d critical anomalies detected", len(anomalies))
```

## Tests to add in `tests/test_orchestrator.py`

```python
def test_health_check_queries_real_sensors():
    # Create orchestrator with real sensors
    orch = Orchestrator({}, FakeRollback(), FakePatchValidator(), FakePrevention())
    health = orch.health_check()
    assert "anomalies" in health
    assert "prevention" in health
    assert health["subsystems"]["safety_guardian"] == "active"

def test_critical_anomaly_triggers_safe_mode():
    orch = Orchestrator({}, FakeRollback(), FakePatchValidator(), FakePrevention())
    # Simulate critical anomaly by mocking guardian
    orch.guardian = FakeGuardianCritical()
    orch.run_main_loop(interval_seconds=0.1)
    assert not orch.running
    assert orch.rollback.safe_points[-1]["label"] == "emergency"

def test_periodic_health_check_does_not_crash():
    orch = Orchestrator({}, FakeRollback(), FakePatchValidator(), FakePrevention())
    orch.running = True
    # Run for 0.2 seconds
    import threading
    def stop_after():
        time.sleep(0.2)
        orch.stop()
    threading.Thread(target=stop_after).start()
    orch.run_main_loop(interval_seconds=0.05)
    assert not orch.running
```

## COMMIT
Message: "feat(integration): wire orchestrator to safety guardian + prevention engine health loop"
