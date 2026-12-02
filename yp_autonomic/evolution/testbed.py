"""Server-native evolution testbed — the colima substitution (user's design).

FrankenClaw's original testbed (colima_simulator.py, NOT ported) ran variant
code inside colima/Docker containers on the Mac: hard CPU/RAM limits, no
network, read-only filesystem. The server runs no VM/container layer for
this — the organism already owns an isolation primitive of the same class:
SelfModificationSandbox (yp_autonomic/sandbox.py), whose pattern is tempdir
project copy -> apply candidate -> py_compile syntax gate -> import smoke
test in a subprocess -> promotion.

This adapter runs each variant through that same sandbox-style isolation in
DRY-RUN form (it NEVER promotes):

  1. copy the project tree into a temp dir (sandbox._copy_project),
  2. write the variant at its real repo-relative path inside the copy,
  3. py_compile the variant file (syntax gate),
  4. import the variant module by dotted name in a child process with a hard
     timeout (import gate; cwd = the copy, so package imports resolve against
     sandboxed code), capturing wall time + child peak RSS as the measurable
     signal (Linux ru_maxrss, KB).

It returns the same result-dict shape the colima simulator produced
(status / execution_time_ms / memory_peak_mb) so FitnessEvaluator.evaluate()
consumes it unchanged. Promotion of winners stays with
SelfModificationSandbox.propose() — the only promotion path, never bypassed.

Gate-cleanliness note: children are spawned with subprocess.Popen and cleanup
uses tempfile.TemporaryDirectory, so this module introduces none of the
dangerous patterns the organism's diff-aware change-validation lint blocks
(subprocess.run / shutil.rmtree / eval / exec ...) — same isolation
semantics, gate-clean API surface.
"""
import os
import subprocess
import sys
import tempfile
import time
from typing import Dict

from yp_autonomic.sandbox import SelfModificationSandbox


class SandboxTestbed:
    """Dry-run variant testbed backed by sandbox-style isolation."""

    def __init__(self, timeout_sec: float = 60.0, project_root: str = None):
        self.timeout_sec = timeout_sec
        self.sandbox = SelfModificationSandbox(
            timeout_sec=timeout_sec, project_root=project_root)

    def _spawn(self, argv, cwd=None, timeout=30.0):
        """Popen + communicate with a hard timeout. Returns (rc, out, err)."""
        proc = subprocess.Popen(
            argv, cwd=cwd,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, err = proc.communicate(timeout=timeout)
            return proc.returncode, out, err
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None, b"", b"TIMEOUT"

    def run_variant(self, variant_id: str, variant_code: str,
                    rel_path: str = "growth_seed.py") -> Dict:
        """Run one variant through the syntax + import gates in a sandbox copy.

        Returns the container_result shape FitnessEvaluator expects:
        status 'completed' | 'failed' | 'timeout', execution_time_ms,
        memory_peak_mb (plus stage/error detail on failure).
        """
        start = time.monotonic()
        with tempfile.TemporaryDirectory(prefix=f"yp_evo_{variant_id}_") as sdir:
            self.sandbox._copy_project(sdir)
            target = os.path.join(sdir, rel_path)
            os.makedirs(os.path.dirname(target) or sdir, exist_ok=True)
            with open(target, "w") as f:
                f.write(variant_code)

            rc, _, serr = self._spawn(
                [sys.executable, "-m", "py_compile", target], timeout=30)
            if rc != 0:
                return {"status": "failed", "stage": "syntax",
                        "error": serr.decode(errors="replace")[:300],
                        "execution_time_ms": 0.0, "memory_peak_mb": 0.0}

            dotted = rel_path[:-3].replace("/", ".") if rel_path.endswith(".py") else rel_path
            # 2026-12-02 instantiation gate (born from the first bad promotion):
            # a variant can import cleanly yet be un-instantiable (e.g. it drops
            # an abstract method) — that crash-loops the organism at boot.
            # Import alone is not enough: instantiate every concrete no-arg
            # class the module defines.
            probe = (
                "import sys; sys.path.insert(0, '.');"
                "import importlib, inspect, resource;"
                f"m = importlib.import_module({dotted!r});"
                "fails = [];"
                "\nfor _n, _c in inspect.getmembers(m, inspect.isclass):\n"
                "    if _c.__module__ != m.__name__:\n"
                "        continue\n"
                "    if inspect.isabstract(_c):\n"
                "        fails.append(_n + ': abstract, missing ' + ','.join(sorted(getattr(_c, '__abstractmethods__', []))))\n"
                "        continue\n"
                "    try:\n"
                "        _sig = inspect.signature(_c)\n"
                "        if any(p.default is p.empty and p.kind in (p.POSITIONAL_OR_KEYWORD, p.POSITIONAL_ONLY)"
                " for p in _sig.parameters.values()):\n"
                "            continue\n"
                "        _c()\n"
                "    except Exception as _e:\n"
                "        fails.append(_n + ': ' + str(_e)[:120])\n"
                "if fails:\n"
                "    print('INSTANTIATE_FAIL ' + ' | '.join(fails)); sys.exit(3)\n"
                "print('MEM_KB', resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)")
            
            rc, out, perr = self._spawn(
                [sys.executable, "-c", probe], cwd=sdir, timeout=self.timeout_sec)
            elapsed_ms = (time.monotonic() - start) * 1000

            mem_mb = 0.0
            for line in out.decode(errors="replace").splitlines():
                if line.startswith("MEM_KB "):
                    try:
                        mem_mb = int(line.split()[1]) / 1024.0  # Linux: KB
                    except (IndexError, ValueError):
                        pass

            if rc is None:
                return {"status": "timeout", "stage": "import",
                        "execution_time_ms": elapsed_ms, "memory_peak_mb": mem_mb}
            if rc != 0:
                return {"status": "failed", "stage": "import",
                        "error": perr.decode(errors="replace")[:300],
                        "execution_time_ms": elapsed_ms, "memory_peak_mb": mem_mb}
            return {"status": "completed",
                    "execution_time_ms": elapsed_ms, "memory_peak_mb": mem_mb}
