"""Self-modification sandbox — test code changes in isolation before promotion."""

import logging
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List

logger = logging.getLogger("yp.autonomic.sandbox")


class SelfModificationSandbox:
    """Isolated environment for testing proposed code changes."""

    def __init__(self, timeout_sec: float = 60.0, project_root: str = None):
        self.timeout_sec = timeout_sec
        self.project_root = project_root or os.path.expanduser("~/yellow_phoenix")
        self._history: List[dict] = []

    def propose(self, change_id: str, description: str, files: Dict[str, str]) -> dict:
        """Propose a code change. Returns result dict with success bool."""
        sandbox_dir = tempfile.mkdtemp(prefix=f"yp_sandbox_{change_id}_")
        logger.info(f"[SANDBOX] {change_id}: {description}")

        try:
            self._copy_project(sandbox_dir)

            for rel_path, content in files.items():
                target = os.path.join(sandbox_dir, rel_path)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w") as f:
                    f.write(content)

            # Syntax check all Python files
            for pf in Path(sandbox_dir).rglob("*.py"):
                result = subprocess.run(
                    [sys.executable, "-m", "py_compile", str(pf)],
                    capture_output=True, timeout=10
                )
                if result.returncode != 0:
                    return {
                        "success": False,
                        "stage": "syntax",
                        "error": f"Syntax error in {pf.name}: {result.stderr.decode()[:200]}",
                    }

            # Import smoke test
            smoke = subprocess.run(
                [sys.executable, "-c",
                 "import sys; sys.path.insert(0, '.'); import yp_autonomic.agent; print('OK')"],
                cwd=sandbox_dir,
                capture_output=True,
                timeout=self.timeout_sec,
            )
            if smoke.returncode != 0:
                return {
                    "success": False,
                    "stage": "import",
                    "error": f"Import test failed: {smoke.stderr.decode()[:200]}",
                }

            # wire-7 (2026-12-16): FrankenClaw 5-layer AST gateway on every proposed .py change.
            # Promoter directory-swap stays OFF per Option C; AST safety + kill-switch enforced here.
            try:
                from yp_autonomic.replication.frankenclaw import FrankenClaw
                claw = FrankenClaw(yp_root=self.project_root)
                for rel_path, content in files.items():
                    if not rel_path.endswith(".py"):
                        continue
                    orig_p = os.path.join(self.project_root, rel_path)
                    base_code = open(orig_p, encoding="utf-8").read() if os.path.exists(orig_p) else None
                    rep = claw.review(content, mutation_type="patch", base_code=base_code)
                    if not (rep.ast_valid and rep.gateway_layers.get("ast_safe", False)
                            and rep.gateway_layers.get("kill_switch", False)
                            and rep.gateway_layers.get("permission_token", True)):
                        return {"success": False, "stage": "frankenclaw_ast",
                                "error": "; ".join(rep.issues)[:300]}
            except Exception as fc_err:
                logger.warning(f"[SANDBOX] FrankenClaw gate error (fail-closed): {fc_err}")
                return {"success": False, "stage": "frankenclaw_error", "error": repr(fc_err)[:200]}

            promoted = self._promote(change_id, description, files)
            self._history.append({
                "change_id": change_id,
                "description": description,
                "timestamp": time.time(),
                "promoted": promoted,
            })
            return {
                "success": promoted,
                "stage": "promoted" if promoted else "rejected",
            }

        except subprocess.TimeoutExpired:
            return {
                "success": False,
                "stage": "timeout",
                "error": f"Timed out after {self.timeout_sec}s",
            }
        except Exception as e:
            return {
                "success": False,
                "stage": "exception",
                "error": str(e),
            }
        finally:
            shutil.rmtree(sandbox_dir, ignore_errors=True)

    def _copy_project(self, dest: str):
        # Copy core package trees
        for d in ["yp_autonomic", "src", "scripts", "command"]:  # 2026-11-30: dashboard joins sandbox scope (self-improving portal)
            src = os.path.join(self.project_root, d)
            if os.path.exists(src) and os.path.isdir(src):
                dst = os.path.join(dest, d)
                shutil.copytree(src, dst, ignore=shutil.ignore_patterns("*.pyc", "__pycache__", ".git"))
        # Copy top-level Python modules that packages import (e.g. yp_bridge)
        for fn in os.listdir(self.project_root):
            src = os.path.join(self.project_root, fn)
            if os.path.isfile(src) and fn.endswith(".py"):
                shutil.copy2(src, os.path.join(dest, fn))
        for fn in ["Cargo.toml", "pyproject.toml", "requirements.txt", "setup.py"]:
            src = os.path.join(self.project_root, fn)
            if os.path.exists(src):
                shutil.copy2(src, os.path.join(dest, fn))

    def _promote(self, change_id: str, description: str, files: Dict[str, str]) -> bool:
        try:
            # CHANGE VALIDATION GATE: Test change before applying
            from yp_autonomic.change_validation import ChangeValidation
            validator = ChangeValidation(project_root=self.project_root)
            for rel_path, content in files.items():
                val_result = validator.validate_file_change(rel_path, content, backup=True)
                if not val_result['success']:
                    logger.error(f"[SANDBOX] Validation failed for {rel_path}: {val_result}")
                    return False

            tag = f"pre-sandbox-{change_id}-{int(time.time())}"
            subprocess.run(
                ["git", "tag", "-a", tag, "-m", f"Sandbox: {description}"],
                cwd=self.project_root, capture_output=True, check=True,
            )
            for rel_path, content in files.items():
                target = os.path.join(self.project_root, rel_path)
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with open(target, "w") as f:
                    f.write(content)
            logger.info(f"[SANDBOX] Promoted {change_id} (tag {tag})")
            return True
        except Exception as e:
            logger.error(f"[SANDBOX] Promotion failed: {e}")
            return False

    def history(self) -> List[dict]:
        return list(self._history)
