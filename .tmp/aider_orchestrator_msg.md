# Yellow Phoenix — Port Module 4: orchestrator.py

Read this file:
~/Desktop/Phoenix All Folders/04_Clean_Rewrite_2.2GB/orchestrator/main_loop.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/orchestrator.py

Create tests at:
~/yellow_phoenix/tests/test_orchestrator.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: control loop, coordination, state propagation, lattice synchronization
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Main control loop that coordinates ALL components
- Must integrate with: rollback_engine, patch_validator, prevention_engine
- Must be callable from the Rust mesh engine via subprocess or FFI
- Event-driven: receives events, dispatches to handlers, maintains state
- Graceful shutdown: on SIGTERM, save state and exit cleanly
- Health check endpoint: report status of all subsystems

## EXPECTED STRUCTURE

class Orchestrator:
    """The central coordination lattice that synchronizes all system components.
    Propagates state changes through the configuration space and ensures
    all nodes remain consistent."""
    
    def __init__(self, config: dict, rollback_engine: RollbackEngine, 
                 patch_validator: PatchValidator, prevention_engine: PreventionEngine):
        ...
    
    def start(self) -> None:
        """Initialize the control loop and begin processing events."""
        ...
    
    def stop(self) -> None:
        """Graceful shutdown: save state coordinates and exit."""
        ...
    
    def process_event(self, event: dict) -> dict:
        """Route an event to the appropriate handler and return result."""
        ...
    
    def health_check(self) -> dict:
        """Report the structural integrity of all subsystems."""
        ...
    
    def run_main_loop(self) -> None:
        """The primary control loop: process events until shutdown signal."""
        ...

## TESTS
- test_orchestrator_starts_and_stops: start, verify running, stop, verify stopped
- test_process_valid_event: send a valid event, get correct response
- test_health_check_reports_all_subsystems: health check includes rollback, patch, prevention status
- test_graceful_shutdown_saves_state: stop() creates a safe point via rollback_engine
- test_invalid_event_returns_error: malformed event returns error, not crash

## COMMIT
Message: "feat(orchestrator): port orchestrator from clean rewrite tree"
