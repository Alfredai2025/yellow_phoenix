# Yellow Phoenix — Port Module 2: patch_validator.py

Read this file:
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/core/patch_validator.py

Create a clean rewrite at:
~/yellow_phoenix/python/core/patch_validator.py

Create tests at:
~/yellow_phoenix/tests/test_patch_validator.py

## RULES
- NO imports from phoenix_, red_phoenix, alfred_, crystal_, or any old tree namespace
- NO biological metaphors (no "cell", "organism", "immune", "healing", "trauma", "DNA")
- Use geometric/physical/systems language: validation gate, boundary check, structural integrity
- NO hardcoded paths — use relative paths or configurable paths
- NO global state — pass dependencies as arguments
- Use Python type hints
- Add docstrings

## CORE LOGIC
- Validate a code patch BEFORE it is applied
- Check for:
  1. Syntax errors (AST parse)
  2. Forbidden imports (no os.system, no subprocess, no eval, no exec)
  3. Hardcoded paths (no /Users/mac/, no absolute paths)
  4. Unsafe operations (no file deletion, no network calls without approval)
- Return: (is_valid: bool, violations: list[str])

## EXPECTED STRUCTURE

class PatchValidator:
    """A boundary gate that verifies structural integrity of code patches
    before they enter the system's configuration space."""
    
    def __init__(self, forbidden_imports: list[str], forbidden_patterns: list[str]):
        ...
    
    def validate_patch(self, patch_code: str, patch_path: Path) -> tuple[bool, list[str]]:
        """Check if a patch passes all boundary gates."""
        ...
    
    def _check_syntax(self, code: str) -> list[str]:
        """Verify the patch is syntactically valid (structural integrity)."""
        ...
    
    def _check_imports(self, code: str) -> list[str]:
        """Verify no forbidden modules enter the boundary."""
        ...
    
    def _check_hardcoded_paths(self, code: str) -> list[str]:
        """Verify no absolute coordinates leak into the system."""
        ...
    
    def _check_unsafe_operations(self, code: str) -> list[str]:
        """Verify no destructive operations are present."""
        ...

## TESTS
- test_valid_patch_passes: simple function definition should pass
- test_forbidden_import_fails: import os should fail
- test_hardcoded_path_fails: /Users/mac/... should fail
- test_syntax_error_fails: broken Python should fail with syntax error
- test_unsafe_operation_fails: os.system() or subprocess.call() should fail

## COMMIT
Message: "feat(patch): port patch_validator from legacy Phoenix"
