
"""Nursery — isolated test runner for proposed mutations.

Copies Yellow to a temp directory, applies a diff, runs smoke tests,
and returns a structured result. Never mutates the live codebase.
"""
import os
import shutil
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class NurseryResult:
    passed: bool
    total_queries: int
    passed_queries: int
    failed: int
    errors: int
    duration_seconds: float
    health_score: float  # 0.0–100.0
    stdout: str
    stderr: str

class Nursery:
    """Isolated smoke-test runner for mutations."""

    def __init__(self, source_dir: Path | str | None = None, timeout: int = 300):
        if source_dir is None:
            source_dir = Path.home() / "yellow_phoenix"
        self.source_dir = Path(source_dir)
        self.timeout = timeout
        self._temp_dir: tempfile.TemporaryDirectory | None = None

    def test_patch(self, diff_text: str | None = None, sample_db: str | None = None) -> NurseryResult:
        """Copy source, apply optional diff, run smoke queries, return result."""
        self._temp_dir = tempfile.TemporaryDirectory(prefix="yellow_nursery_")
        test_dir = Path(self._temp_dir.name)
        try:
            # Copy source into existing temp dir
            shutil.copytree(self.source_dir, test_dir, dirs_exist_ok=True, ignore=shutil.ignore_patterns(
                ".git", "__pycache__", "*.pyc", ".venv", "node_modules",
                "data/*.db", "data/*.bin", "logs", "*.bak*"
            ))
            # Apply diff if provided
            if diff_text:
                patch_path = test_dir / "mutation.patch"
                patch_path.write_text(diff_text)
                proc = subprocess.run(
                    ["patch", "-p1", "-i", str(patch_path)],
                    cwd=test_dir, capture_output=True, text=True
                )
                if proc.returncode != 0:
                    return NurseryResult(
                        passed=False, total_queries=0, passed_queries=0,
                        failed=1, errors=1, duration_seconds=0.0, health_score=0.0,
                        stdout="", stderr=f"Patch failed: {proc.stderr}"
                    )
            # Run smoke test
            return self._run_smoke(test_dir, sample_db)
        finally:
            if self._temp_dir:
                self._temp_dir.cleanup()

    def _run_smoke(self, test_dir: Path, sample_db: str | None) -> NurseryResult:
        t0 = time.time()
        env = os.environ.copy()
        env["YP_ROOT"] = str(test_dir)
        if sample_db:
            env["YP_DB_PATH"] = sample_db
        # Run a minimal Python smoke test
        script = f"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path({repr(str(test_dir))})))
try:
    from yp_bridge import RustBridge
    rb = RustBridge()
    print("RUST_BRIDGE_OK")
except Exception as e:
    print(f"RUST_BRIDGE_FAIL: {{e}}")
    sys.exit(1)
try:
    import yp_autonomic.enterprise_soak
    print("ENTERPRISE_OK")
except Exception as e:
    print(f"ENTERPRISE_FAIL: {{e}}")
    sys.exit(1)
print("SMOKE_PASS")
"""
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True, text=True, timeout=self.timeout, env=env
        )
        duration = time.time() - t0
        stdout = proc.stdout
        stderr = proc.stderr
        passed = proc.returncode == 0 and "SMOKE_PASS" in stdout
        health = 100.0 if passed else 0.0
        return NurseryResult(
            passed=passed, total_queries=1, passed_queries=1 if passed else 0,
            failed=0 if passed else 1, errors=0 if passed else 1,
            duration_seconds=duration, health_score=health,
            stdout=stdout, stderr=stderr
        )
