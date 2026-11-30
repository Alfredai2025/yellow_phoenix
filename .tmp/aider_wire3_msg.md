# Yellow Phoenix — Integration Wire 3: Orchestrator → Self-Mod Autopoiesis Loop

Modify `python/core/orchestrator.py` to integrate with `SelfModActuator` for autonomous self-repair.

## Current state
Orchestrator detects anomalies via SafetyGuardian but doesn't act on them. It needs to trigger self-modification proposals when health issues are detected.

## Changes needed

1. In `Orchestrator.__init__`, add self-mod actuator:
```python
from python.core.autonomic.self_mod import SelfModActuator

def __init__(self, config: dict, rollback_engine, patch_validator, 
             prevention_engine, self_mod_actuator: Optional[SelfModActuator] = None):
    ...
    self.self_mod = self_mod_actuator
```

2. In `Orchestrator._enter_safe_mode()`, add self-mod trigger:
```python
def _enter_safe_mode(self, anomalies: list[dict]) -> None:
    """Enter safe mode and trigger autonomous repair proposals."""
    self.running = False
    logger.critical("ENTERED SAFE MODE: %d anomalies", len(anomalies))
    
    # Create emergency safe point
    if self.rollback:
        self.rollback.create_safe_point(
            {"reason": "critical_anomaly", "anomalies": anomalies},
            "emergency"
        )
    
    # Trigger self-mod repair proposals if actuator is available
    if self.self_mod:
        for anomaly in anomalies:
            observation = {
                "target_module": anomaly.get("subsystem", "unknown"),
                "symptom": anomaly.get("description", "unspecified anomaly"),
                "severity": "high" if anomaly.get("severity") == "critical" else "medium"
            }
            proposal = self.self_mod.generate_proposal(observation)
            pid = self.self_mod.submit_proposal(proposal)
            logger.info("Autonomous repair proposal %s submitted for %s", pid, observation["target_module"])
```

3. In `Orchestrator.run_main_loop()`, add self-mod health recovery:
```python
def run_main_loop(self, interval_seconds: float = 5.0) -> None:
    while self.running:
        # ... existing event processing ...
        
        # Periodic boundary scan
        health = self.health_check()
        if health["status"] == "critical":
            self._enter_safe_mode(health.get("anomaly_details", []))
            break
        
        # Self-mod: if warnings persist for N cycles, propose preventive fixes
        if health["status"] == "warn" and self.self_mod:
            self._propose_preventive_fixes(health)
        
        time.sleep(interval_seconds)

def _propose_preventive_fixes(self, health: dict) -> None:
    """Generate preventive self-mod proposals for warning-level anomalies."""
    for detail in health.get("anomaly_details", []):
        if detail.get("severity") == "warn":
            observation = {
                "target_module": detail.get("subsystem", "unknown"),
                "symptom": detail.get("description", "performance degradation"),
                "severity": "medium"
            }
            proposal = self.self_mod.generate_proposal(observation)
            self.self_mod.submit_proposal(proposal)
            logger.info("Preventive proposal submitted for %s", observation["target_module"])
```

## Tests to add in `tests/test_orchestrator.py`

```python
def test_safe_mode_triggers_self_mod_repair():
    from python.core.autonomic.self_mod import SelfModActuator
    
    fake_gate = FakeProposalGate()
    fake_validator = FakePatchValidator()
    fake_rollback = FakeRollback()
    self_mod = SelfModActuator(fake_gate, fake_validator, fake_rollback)
    
    orch = Orchestrator({}, fake_rollback, fake_validator, FakePrevention(), self_mod)
    orch.running = True
    
    # Simulate critical anomaly
    anomalies = [{"subsystem": "network", "description": "connection timeout", "severity": "critical"}]
    orch._enter_safe_mode(anomalies)
    
    # Self-mod should have generated a proposal
    assert len(fake_gate._store) >= 1

def test_warning_triggers_preventive_fix():
    from python.core.autonomic.self_mod import SelfModActuator
    
    fake_gate = FakeProposalGate()
    fake_validator = FakePatchValidator()
    fake_rollback = FakeRollback()
    self_mod = SelfModActuator(fake_gate, fake_validator, fake_rollback)
    
    orch = Orchestrator({}, fake_rollback, fake_validator, FakePrevention(), self_mod)
    
    # Simulate warning health check
    health = {
        "status": "warn",
        "anomaly_details": [{"subsystem": "memory", "description": "high usage", "severity": "warn"}]
    }
    orch._propose_preventive_fixes(health)
    
    # Should have generated preventive proposal
    assert len(fake_gate._store) >= 1

def test_critical_anomaly_creates_safe_point_and_stops():
    from python.core.autonomic.self_mod import SelfModActuator
    
    fake_gate = FakeProposalGate()
    fake_validator = FakePatchValidator()
    fake_rollback = FakeRollback()
    self_mod = SelfModActuator(fake_gate, fake_validator, fake_rollback)
    
    orch = Orchestrator({}, fake_rollback, fake_validator, FakePrevention(), self_mod)
    orch.running = True
    
    anomalies = [{"subsystem": "disk", "description": "full", "severity": "critical"}]
    orch._enter_safe_mode(anomalies)
    
    assert not orch.running
    assert len(fake_rollback.safe_points) >= 1
```

## COMMIT
Message: "feat(integration): wire orchestrator to self-mod actuator — closed autopoiesis loop"
