# Yellow Phoenix — Integration Wire 2 FIX

Fix `python/core/autonomic/self_mod.py` and `tests/test_self_mod.py` to use the ACTUAL APIs of the already-ported modules.

## Actual APIs to respect

1. `python.core.proposal_gate.Proposal` dataclass fields:
   - `proposal_id: str`
   - `description: str`
   - `patch_code: str`
   - `target_path: Path`
   - `author: str`
   - `timestamp: str`  # ISO-8601, required

2. `python.core.proposal_gate.ProposalGate` public methods:
   - `submit(proposal: Proposal) -> str`
   - `validate(proposal_id: str) -> Tuple[bool, List[str]]`
   - `vote(proposal_id: str) -> ConsensusResult`
   - `execute(proposal_id: str) -> Tuple[bool, str]`
   - `verify(proposal_id: str) -> Tuple[bool, List[str]]`
   - `finalize(proposal_id: str) -> Tuple[bool, str]`
   - Internal storage: `gate._proposals[proposal_id]` is a dict with keys `"proposal"`, `"validated"`, `"vote_approved"`, `"safe_point"`, `"executed"`, `"verified"`.
   - There is NO `status()` or `get_proposal()` method.

3. `python.core.patch_validator.PatchValidator`:
   - Method: `validate_patch(patch_code: str, patch_path: Path) -> Tuple[bool, List[str]]`

4. `python.core.rollback_engine.RollbackEngine`:
   - Method: `create_safe_point(target_path: Path) -> str`
   - Method: `rollback(safe_point_id: str) -> bool`
   - There is NO `rollback_to_last_safe_point()`.

## Required changes

### `python/core/autonomic/self_mod.py`
- In `submit_proposal`, add the required `timestamp` field when constructing `Proposal`.
- In `execute_approved`, drive the real gate workflow instead of calling non-existent `status()`/`get_proposal()`:
  1. Retrieve the stored proposal from `self.proposal_gate._proposals[proposal_id]["proposal"]`.
  2. Run `self.proposal_gate.validate(proposal_id)`.
  3. Run `self.proposal_gate.vote(proposal_id)` and check `result.approved`.
  4. Run `self.proposal_gate.execute(proposal_id)`.
  5. Run `self.proposal_gate.verify(proposal_id)`.
  6. Run `self.proposal_gate.finalize(proposal_id)`.
  7. Return `(True, "committed")` on success, or `(False, reason)` on failure.
- Optionally, also validate the patch with `self.patch_validator.validate_patch(...)` before execution.
- In `learn_from_outcome`, retrieve the stored proposal to get `target_path.stem`. On failure, retrieve the safe_point id from the gate state and call `self.rollback_engine.rollback(safe_point_id)`.

### `tests/test_self_mod.py`
- Update fakes to match real signatures.
- `FakeRollback.create_safe_point(self, target_path: Path) -> str` and `rollback(self, safe_point_id: str) -> bool`.
- The new integration tests should use these fakes or real modules with temporary directories. Keep tests side-effect-free and fast.
- Ensure the old tests still pass with the new actuator implementation.

## Goal
All tests in `tests/test_self_mod.py` pass.
