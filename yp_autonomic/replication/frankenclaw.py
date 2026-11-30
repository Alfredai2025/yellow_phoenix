
"""FrankenClaw — AST-based code mutation safety gate.

Enforces a 5-layer gateway on all code mutations before they touch production.
Adapted from red-phoenix prototype to use current Yellow safety stack.
"""
import ast
import time
import os
from pathlib import Path
from dataclasses import dataclass, field

# Banned imports for self-modification
_BANNED_IMPORTS = {"subprocess", "os", "sys", "shutil", "ctypes", "mmap"}
_BANNED_CALLS = {"exec", "eval", "__import__", "compile"}
_EXEC_NODE = (ast.Exec,) if hasattr(ast, "Exec") else ()

@dataclass
class MutationReport:
    safe: bool
    issues: list[str]
    ast_valid: bool
    gateway_layers: dict[str, bool] = field(default_factory=dict)

class FrankenClaw:
    """5-layer evolution gateway."""

    # Layer 1: Must edit source to enable auto-approve.
    _AUTO_APPROVE_ENABLED = False

    def __init__(self, yp_root: str | None = None) -> None:
        self.yp_root = Path(yp_root) if yp_root else Path.home() / "yellow_phoenix"
        self.kill_switch = self.yp_root / "data" / "kill_switch.flag"

    def review(self, code: str, mutation_type: str = "patch", base_code: str | None = None) -> MutationReport:
        """Run all 5 gateway layers on proposed code."""
        layers = {}
        issues = []

        # Layer 2: Kill switch check
        layers["kill_switch"] = not self.kill_switch.exists()
        if self.kill_switch.exists():
            issues.append("Layer 2 FAIL: kill switch is active")

        # Layer 3: AST validation
        ast_valid, ast_safe, ast_issues = self._check_ast(code, base_code)
        layers["ast_valid"] = ast_valid
        layers["ast_safe"] = ast_safe
        issues.extend(ast_issues)

        # Layer 4: Permission token (only required for architecture mutations)
        token_path = self.yp_root / "data" / "mutation_token.txt"
        token_ok = token_path.exists() or mutation_type != "architecture"
        layers["permission_token"] = token_ok
        if not token_ok:
            issues.append("Layer 4 FAIL: mutation token missing for architecture change")

        # Layer 5: Cooldown (60 min between mutations)
        layers["cooldown"] = self._check_cooldown()
        if not layers["cooldown"]:
            issues.append("Layer 5 FAIL: 60-minute cooldown active")

        # Auto-approve flag only gates architecture mutations
        auto_ok = self._AUTO_APPROVE_ENABLED or mutation_type != "architecture"
        layers["auto_approve"] = auto_ok
        if not auto_ok:
            issues.append("Layer 1 FAIL: architecture mutations require manual enable")

        safe = ast_valid and ast_safe and layers["kill_switch"] and layers["cooldown"] and token_ok and auto_ok
        return MutationReport(safe=safe, issues=issues, ast_valid=ast_valid, gateway_layers=layers)

    def _check_ast(self, code: str, base_code: str | None = None):
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, False, [f"Syntax error: {exc}"]
        issues = []
        base_imports = set()
        if base_code:
            try:
                base_tree = ast.parse(base_code)
                for node in ast.walk(base_tree):
                    if isinstance(node, ast.Import):
                        for alias in node.names:
                            base_imports.add(("import", alias.name))
                    if isinstance(node, ast.ImportFrom):
                        base_imports.add(("from", node.module or ""))
            except Exception:
                pass
        for node in ast.walk(tree):
            if _EXEC_NODE and isinstance(node, _EXEC_NODE):
                issues.append(f"Banned AST node: {type(node).__name__}")
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if ("import", alias.name) in base_imports:
                        continue
                    mod = alias.name.split(".")[0]
                    if mod in _BANNED_IMPORTS:
                        issues.append(f"Banned import: {alias.name}")
            if isinstance(node, ast.ImportFrom):
                if ("from", node.module or "") in base_imports:
                    continue
                mod = (node.module or "").split(".")[0]
                if mod in _BANNED_IMPORTS:
                    issues.append(f"Banned import from: {node.module}")
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Name) and node.func.id in _BANNED_CALLS:
                    issues.append(f"Banned call: {node.func.id}")
        return True, len(issues) == 0, issues

    def _check_cooldown(self) -> bool:
        last_path = self.yp_root / "data" / "last_mutation.txt"
        if not last_path.exists():
            return True
        try:
            last = float(last_path.read_text().strip())
            return (time.time() - last) > 3600
        except Exception:
            return True

    def record_mutation(self):
        (self.yp_root / "data" / "last_mutation.txt").write_text(str(time.time()))
