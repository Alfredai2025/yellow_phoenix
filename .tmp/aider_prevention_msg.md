# Yellow Phoenix — Port Module 3: prevention_engine.py

Read this file:
~/Desktop/Phoenix All Folders/04_Clean_Rewrite_2.2GB/runtime/prevention_engine.py

Create a clean rewrite at:
~/yellow_phoenix/python/security/prevention_engine.py

Create tests at:
~/yellow_phoenix/tests/test_prevention_engine.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: boundary, prevention layer, structural guard, anomaly detection
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Detect and PREVENT unsafe operations BEFORE they execute
- Layered checks:
  1. Static analysis: scan proposed code for known dangerous patterns
  2. Dynamic monitoring: watch running processes for anomalous behavior
  3. Behavioral heuristics: flag operations that deviate from expected patterns
- Must integrate with: patch_validator (validate first), orchestrator (coordinate prevention), safety_guardian (alert on anomalies)
- Return: (is_safe: bool, prevention_level: str, details: list[str])

## EXPECTED STRUCTURE

class PreventionEngine:
    """A structural guard that monitors the boundary between safe and unsafe operations.
    Uses layered geometric checks to detect anomalies before they enter the system."""
    
    def __init__(self, config_path: Optional[Path] = None):
        ...
    
    def check_static(self, code: str) -> tuple[bool, list[str]]:
        """Static boundary scan: analyze code without executing."""
        ...
    
    def check_dynamic(self, process_info: dict) -> tuple[bool, list[str]]:
        """Dynamic boundary scan: monitor running process behavior."""
        ...
    
    def check_behavioral(self, operation_history: list[dict]) -> tuple[bool, list[str]]:
        """Behavioral boundary scan: detect anomalous patterns in operation history."""
        ...
    
    def prevent(self, operation: dict) -> tuple[bool, str, list[str]]:
        """Full prevention gate: run all three checks and return verdict."""
        ...

## TESTS
- test_safe_operation_passes: normal file read should pass
- test_dangerous_static_pattern_fails: code with eval() should fail static check
- test_anomalous_behavior_fails: too many file deletions in sequence should fail behavioral
- test_prevention_levels: verify prevention_level is "none", "warn", or "block"
- test_integration_with_patch_validator: if patch_validator says invalid, prevention should block

## COMMIT
Message: "feat(prevention): port prevention_engine from clean rewrite tree"
