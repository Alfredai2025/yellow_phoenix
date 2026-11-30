# Yellow Phoenix — Integration Wire 2: Self-Mod Autopoiesis Loop

Modify `python/core/autonomic/self_mod.py` to integrate with real `ProposalGate`, `PatchValidator`, and `RollbackEngine` instances.

## Current state
SelfModActuator uses abstract interfaces (ProposalGate, PatchValidator, RollbackEngine). It needs to work with real implementations.

## Changes needed

1. In `SelfModActuator.__init__`, accept real instances:
```python
from python.core.proposal_gate import ProposalGate, Proposal
from python.core.patch_validator import PatchValidator
from python.core.rollback_engine import RollbackEngine

def __init__(self, proposal_gate: ProposalGate, patch_validator: PatchValidator, rollback_engine: RollbackEngine):
    self.proposal_gate = proposal_gate
    self.patch_validator = patch_validator
    self.rollback_engine = rollback_engine
    self._outcome_stats = {}
```

2. In `SelfModActuator.submit_proposal()`, wire to real gate:
```python
def submit_proposal(self, proposal: SelfModificationProposal) -> str:
    """Submit a proposal to the real gate for validation and consensus."""
    # Convert SelfModificationProposal to ProposalGate's Proposal format
    gate_proposal = Proposal(
        proposal_id=proposal.proposal_id,
        description=proposal.rationale,
        patch_code=proposal.patch_code,
        target_path=Path(proposal.target_module.replace(".", "/") + ".py"),
        author="self_mod_actuator",
    )
    return self.proposal_gate.submit(gate_proposal)
```

3. In `SelfModActuator.execute_approved()`, wire to real rollback + validator:
```python
def execute_approved(self, proposal_id: str) -> tuple[bool, str]:
    """Execute an approved proposal using real rollback and validator."""
    # Check proposal is approved
    status = self.proposal_gate.status(proposal_id)
    if status != "approved":
        return False, f"Proposal {proposal_id} status is '{status}', not approved"
    
    # Get the proposal
    proposal = self.proposal_gate.get_proposal(proposal_id)
    if proposal is None:
        return False, f"Proposal {proposal_id} not found"
    
    # Create safe point BEFORE execution
    safe_id = self.rollback_engine.create_safe_point(
        {"module": proposal.target_path.stem, "proposal_id": proposal_id},
        f"pre_self_mod_{proposal_id}"
    )
    
    # Validate patch
    is_valid, violations = self.patch_validator.validate_patch(proposal.patch_code, proposal.target_path)
    if not is_valid:
        return False, f"Validation failed: {violations}"
    
    # Apply patch (in integration test, we simulate this)
    # In production, this would write to the actual file
    return True, f"Executed safely with rollback point {safe_id}"
```

4. In `SelfModActuator.learn_from_outcome()`, wire to real proposal gate status:
```python
def learn_from_outcome(self, proposal_id: str, success: bool, metrics: dict) -> None:
    """Learn from execution outcome using real proposal data."""
    proposal = self.proposal_gate.get_proposal(proposal_id)
    target = proposal.target_path.stem if proposal else "unknown"
    
    if target not in self._outcome_stats:
        self._outcome_stats[target] = {"successes": 0, "failures": 0}
    
    if success:
        self._outcome_stats[target]["successes"] += 1
    else:
        self._outcome_stats[target]["failures"] += 1
        # On failure, consider rollback
        self.rollback_engine.rollback_to_last_safe_point(target)
```

## Tests to add in `tests/test_self_mod.py`

```python
def test_self_mod_submits_to_real_gate():
    from python.core.proposal_gate import ProposalGate
    from python.core.patch_validator import PatchValidator
    from python.core.rollback_engine import RollbackEngine
    
    gate = ProposalGate(FakePatchValidator(), FakeConsensus(), FakeRollback())
    validator = PatchValidator(["os", "subprocess"], ["eval", "exec"])
    rollback = RollbackEngine(Path("/tmp/test_rollback"), max_snapshots=5)
    
    actuator = SelfModActuator(gate, validator, rollback)
    
    proposal = actuator.generate_proposal({"target_module": "test_module", "symptom": "slow performance", "severity": "medium"})
    pid = actuator.submit_proposal(proposal)
    assert pid == proposal.proposal_id

def test_self_mod_executes_with_real_rollback():
    from python.core.proposal_gate import ProposalGate
    from python.core.patch_validator import PatchValidator
    from python.core.rollback_engine import RollbackEngine
    
    gate = ProposalGate(FakePatchValidator(), FakeConsensus(), FakeRollback())
    validator = PatchValidator(["os", "subprocess"], ["eval", "exec"])
    rollback = RollbackEngine(Path("/tmp/test_rollback"), max_snapshots=5)
    
    actuator = SelfModActuator(gate, validator, rollback)
    
    proposal = actuator.generate_proposal({"target_module": "test_module", "symptom": "bug", "severity": "high"})
    pid = actuator.submit_proposal(proposal)
    
    # Approve the proposal in the fake gate
    gate._proposals[pid].status = "approved"
    
    ok, msg = actuator.execute_approved(pid)
    assert ok, msg
    assert "rollback point" in msg

def test_self_mod_learns_from_failure_and_rolls_back():
    from python.core.proposal_gate import ProposalGate
    from python.core.patch_validator import PatchValidator
    from python.core.rollback_engine import RollbackEngine
    
    gate = ProposalGate(FakePatchValidator(), FakeConsensus(), FakeRollback())
    validator = PatchValidator(["os", "subprocess"], ["eval", "exec"])
    rollback = RollbackEngine(Path("/tmp/test_rollback"), max_snapshots=5)
    
    actuator = SelfModActuator(gate, validator, rollback)
    
    proposal = actuator.generate_proposal({"target_module": "test_module", "symptom": "bug", "severity": "high"})
    pid = actuator.submit_proposal(proposal)
    
    # Learn from failure
    actuator.learn_from_outcome(pid, False, {"target_module": "test_module"})
    assert actuator._outcome_stats["test_module"]["failures"] == 1
```

## COMMIT
Message: "feat(integration): wire self_mod actuator to proposal gate + rollback engine autopoiesis loop"
