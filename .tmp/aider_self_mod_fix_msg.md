Fix `python/core/autonomic/self_mod.py` to match the real APIs of the already-ported modules.

Required changes ONLY:

1. Add `from datetime import datetime, timezone` at the top.
2. Add `ProposalGateError` to the import from `python.core.proposal_gate`.
3. In `submit_proposal`, add `timestamp=datetime.now(timezone.utc).isoformat()` when constructing `Proposal`.
4. Replace `execute_approved` with this exact implementation:

```python
def execute_approved(self, proposal_id: str) -> Tuple[bool, str]:
    """Execute an approved proposal using real rollback and validator."""
    state = self.proposal_gate._proposals.get(proposal_id)
    if state is None:
        return False, f"Proposal {proposal_id} not found in gate"

    proposal = state["proposal"]

    is_valid, violations = self.patch_validator.validate_patch(
        proposal.patch_code, proposal.target_path
    )
    if not is_valid:
        return False, f"Patch validation failed: {violations}"

    ok, gate_violations = self.proposal_gate.validate(proposal_id)
    if not ok:
        return False, f"Gate validation failed: {gate_violations}"

    result = self.proposal_gate.vote(proposal_id)
    if not bool(getattr(result, "approved", False)):
        return False, "Consensus vote not approved"

    try:
        exec_ok, exec_msg = self.proposal_gate.execute(proposal_id)
    except ProposalGateError as exc:
        return False, f"Execution failed: {exc}"
    if not exec_ok:
        return False, f"Execution failed: {exec_msg}"

    ver_ok, ver_viols = self.proposal_gate.verify(proposal_id)
    if not ver_ok:
        return False, f"Verification failed: {ver_viols}"

    fin_ok, fin_msg = self.proposal_gate.finalize(proposal_id)
    if not fin_ok:
        return False, fin_msg

    return True, "committed"
```

5. Replace `learn_from_outcome` with this exact implementation (keep the logging at the end):

```python
def learn_from_outcome(self, proposal_id: str, success: bool, metrics: Dict[str, Any]) -> None:
    """Learn from execution outcome using real proposal data."""
    state = self.proposal_gate._proposals.get(proposal_id)
    proposal = state["proposal"] if state else None
    target = proposal.target_path.stem if proposal is not None else "unknown"

    if target not in self._outcome_stats:
        self._outcome_stats[target] = {"successes": 0, "failures": 0}

    if success:
        self._outcome_stats[target]["successes"] += 1
    else:
        self._outcome_stats[target]["failures"] += 1
        safe_point = state.get("safe_point") if state else None
        if safe_point:
            self.rollback_engine.rollback(safe_point)

    total = sum(self._outcome_stats[target].values())
    logger.info(
        "learning updated for %s: %d attempts, %d successes, %d failures; proposal=%s",
        target,
        total,
        self._outcome_stats[target]["successes"],
        self._outcome_stats[target]["failures"],
        proposal_id,
    )
```

Do not change anything else in this file.
