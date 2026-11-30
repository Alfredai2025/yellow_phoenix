# Yellow Phoenix — Port Module 6: proposal_gate.py

Read this file:
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/core/proposal_gate.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/proposal_gate.py

Create tests at:
~/yellow_phoenix/tests/test_proposal_gate.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: gate, boundary, proposal coordinate, approval lattice, execution path
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Gatekeeper for self-modification proposals
- Approval workflow: propose → validate → vote → execute → verify → commit or rollback
- Must integrate with: patch_validator (validate first), consensus (vote), rollback_engine (safe point before execute)
- A proposal is a code change that the system wants to apply to itself
- The gate ensures: validation passes, consensus approves, rollback point exists, execution succeeds, verification passes

## EXPECTED STRUCTURE

class Proposal:
    """A coordinate in the modification space representing a proposed change."""
    proposal_id: str
    description: str
    patch_code: str
    target_path: Path
    author: str
    timestamp: str

class ProposalGate:
    """A boundary gate that controls the flow of self-modification proposals
    through the system's configuration space."""
    
    def __init__(self, patch_validator: PatchValidator, 
                 consensus_engine: ConsensusEngine,
                 rollback_engine: RollbackEngine):
        ...
    
    def submit(self, proposal: Proposal) -> str:
        """Submit a proposal coordinate to the gate for processing."""
        ...
    
    def validate(self, proposal_id: str) -> tuple[bool, list[str]]:
        """Run the proposal through the validation boundary (patch_validator)."""
        ...
    
    def vote(self, proposal_id: str) -> ConsensusResult:
        """Collect weighted votes from the consensus lattice."""
        ...
    
    def execute(self, proposal_id: str) -> tuple[bool, str]:
        """Execute the approved proposal after creating a safe point."""
        ...
    
    def verify(self, proposal_id: str) -> tuple[bool, list[str]]:
        """Verify the executed proposal did not break structural integrity."""
        ...
    
    def finalize(self, proposal_id: str) -> tuple[bool, str]:
        """Commit the proposal or rollback to the safe point."""
        ...

## TESTS
- test_valid_proposal_passes_all_gates: good proposal → validate → vote → execute → verify → commit
- test_invalid_proposal_blocked_at_validation: bad syntax → blocked at validation, never voted
- test_rejected_proposal_never_executed: vote fails → never executed, safe point not created
- test_failed_verification_triggers_rollback: execute succeeds but verify fails → rollback to safe point
- test_proposal_id_unique: two proposals with same ID → second rejected as duplicate

## COMMIT
Message: "feat(proposal): port proposal_gate from legacy Phoenix"
