# Yellow Phoenix — Port Module 7: self_mod.py

Read this file:
~/Desktop/red-phoenix/phoenix_unified/core/autonomic/actuators/self_mod.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/autonomic/self_mod.py

Create tests at:
~/yellow_phoenix/tests/test_self_mod.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: autopoiesis actuator, self-modification, configuration space traversal, lattice evolution
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Generate, validate, and apply self-modification proposals
- This is the autopoiesis actuator — the system modifying its own configuration
- Must integrate with: proposal_gate (submit proposals), patch_validator (validate), consensus (vote), rollback_engine (safe points)
- Two modes:
  1. Passive: monitor system state, detect improvement opportunities, generate proposals
  2. Active: execute approved proposals, verify results, learn from outcomes
- Safety: NEVER modify without validation, consensus, and rollback point

## EXPECTED STRUCTURE

class SelfModificationProposal:
    """A proposed trajectory through the system's configuration space."""
    proposal_id: str
    target_module: str
    change_type: str  # "refactor", "optimize", "extend", "fix"
    patch_code: str
    rationale: str
    expected_outcome: str

class SelfModActuator:
    """The autopoiesis actuator that enables the system to modify its own
    configuration space through validated, consensus-approved trajectories."""
    
    def __init__(self, proposal_gate: ProposalGate, 
                 patch_validator: PatchValidator,
                 rollback_engine: RollbackEngine):
        ...
    
    def observe(self, system_state: dict) -> list[SelfModificationProposal]:
        """Observe the current configuration space and identify improvement opportunities."""
        ...
    
    def generate_proposal(self, observation: dict) -> SelfModificationProposal:
        """Generate a modification trajectory based on an observation."""
        ...
    
    def submit_proposal(self, proposal: SelfModificationProposal) -> str:
        """Submit a proposal to the gate for validation and consensus."""
        ...
    
    def execute_approved(self, proposal_id: str) -> tuple[bool, str]:
        """Execute an approved proposal after creating a safe point."""
        ...
    
    def learn_from_outcome(self, proposal_id: str, success: bool, metrics: dict) -> None:
        """Update the actuator's model based on execution outcomes."""
        ...

## TESTS
- test_observe_identifies_opportunity: given a system state with a known issue, generate a proposal
- test_generate_proposal_has_valid_structure: generated proposal has all required fields
- test_submit_proposal_to_gate: proposal is submitted and returns a proposal_id
- test_execute_approved_modification: approved proposal is executed, safe point created first
- test_learn_from_success_updates_model: successful proposal updates the learning model

## COMMIT
Message: "feat(autonomic): port self_mod actuator from legacy Phoenix"
