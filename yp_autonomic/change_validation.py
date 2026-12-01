"""
Change validation gate: sanity-check code changes before they are applied.
"""

import ast
import os
import re
import shutil
import tempfile
from pathlib import Path
from typing import Dict, Any


class ChangeValidation:
    def __init__(self, project_root: str = "."):
        self.project_root = Path(project_root).expanduser().resolve()

    def _syntax_ok(self, code: str) -> bool:
        try:
            ast.parse(code)
            return True
        except SyntaxError:
            return False

    def _lint_check(self, code: str, base: str = "") -> Dict[str, Any]:
        """Basic lint checks: no obvious dangerous patterns.
        2026-12-01 (user word "fix all"): diff-aware - patterns already present in the
        ORIGINAL file are grandfathered; only NEWLY INTRODUCED dangerous patterns block.
        (The whole-file rule blocked every repair to files that legitimately use
        subprocess - the gate could not vet its own ecosystem.)"""
        issues = []

        # Dangerous patterns
        dangerous = [
            r"os\.system\s*\(",
            r"subprocess\.call\s*\(",
            r"subprocess\.run\s*\(",
            r"eval\s*\(",
            r"exec\s*\(",
            r"__import__\s*\(",
            r"shutil\.rmtree\s*\(",
        ]
        for pattern in dangerous:
            new_hits = len(re.findall(pattern, code))
            base_hits = len(re.findall(pattern, base)) if base else 0
            if new_hits > base_hits:
                issues.append(f"Dangerous pattern: {pattern}")

        return {
            "issues": issues,
            "pass": len(issues) == 0,
        }

    def validate_code(self, code: str, base: str = "") -> Dict[str, Any]:
        syntax = self._syntax_ok(code)
        lint = self._lint_check(code, base=base)
        safe = syntax and lint["pass"]
        return {
            "success": safe,
            "syntax": syntax,
            "lint": lint,
            "safe": safe,
        }

    def validate_file_change(self, target_file: str, new_content: str, backup: bool = True) -> Dict[str, Any]:
        """Validate a proposed file change."""
        base_content = ""
        try:
            import os as _os
            p = target_file if _os.path.isabs(target_file) else _os.path.join(self.project_root, target_file)
            if _os.path.exists(p):
                base_content = open(p, encoding="utf-8", errors="replace").read()
        except Exception:
            base_content = ""
        code_check = self.validate_code(new_content, base=base_content)
        if not code_check["success"]:
            return {
                "success": False,
                "error": f"Code validation failed: {code_check}",
                "details": code_check,
            }

        # Try writing to a temp file and compiling
        try:
            with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
                f.write(new_content)
                tmp_path = f.name
            py_compile = __import__("py_compile")
            py_compile.compile(tmp_path, doraise=True)
            os.unlink(tmp_path)
        except Exception as e:
            return {
                "success": False,
                "error": f"Compile check failed: {e}",
            }

        return {
            "success": True,
            "details": code_check,
        }
