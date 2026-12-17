#!/usr/bin/env python3
"""Fix C (2026-12-17, user-approved): daily self-code compile audit.
Checks that the organism's own Python files compile (in-memory, zero .pyc writes)
and yp_autonomic.* imports resolve. Optional --with-rust runs `cargo check --lib`
in an ISOLATED temp copy + dedicated CARGO_TARGET_DIR (never touches live src/ or target/),
only when load1 <= 3.0 and no camp-worker is active.
Writes data/self_code_audit.json (consumed by scripts/self_diagnosis.py).
"""
import ast
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

BASE = Path(os.getenv("YP_BASE_DIR", "/root/yellow_phoenix"))
OUT = BASE / "data" / "self_code_audit.json"


def audit_python():
    errors = []
    checked = 0
    for sub in ("yp_autonomic", "scripts"):
        root = BASE / sub
        if not root.exists():
            continue
        for p in sorted(root.rglob("*.py")):
            if any(part in ("__pycache__", ".venv", "data", "target") for part in p.parts):
                continue
            rel = str(p.relative_to(BASE))
            try:
                src = p.read_text(encoding="utf-8")
                compile(src, rel, "exec")
                tree = ast.parse(src, filename=rel)
                checked += 1
                _guarded_lines = set()
                for _t in ast.walk(tree):
                    if isinstance(_t, ast.Try):
                        for _b in _t.body + _t.orelse + _t.finalbody:
                            for _n in ast.walk(_b):
                                _guarded_lines.add(getattr(_n, "lineno", -1))
                for node in ast.walk(tree):
                    mod = None
                    if getattr(node, "lineno", -1) in _guarded_lines:
                        continue
                    if isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("yp_autonomic"):
                        mod = node.module
                    elif isinstance(node, ast.Import):
                        for a in node.names:
                            if a.name.startswith("yp_autonomic"):
                                parts = a.name.split(".")
                                if not (BASE / Path(*parts).with_suffix(".py")).exists() and not (BASE / Path(*parts) / "__init__.py").exists():
                                    errors.append({"file": rel, "line": node.lineno, "error": f"unresolved import {a.name}"})
                    if mod:
                        parts = mod.split(".")
                        if not (BASE / Path(*parts).with_suffix(".py")).exists() and not (BASE / Path(*parts) / "__init__.py").exists():
                            errors.append({"file": rel, "line": node.lineno, "error": f"unresolved import {mod}"})
            except Exception as e:
                errors.append({"file": rel, "line": getattr(e, "lineno", None), "error": f"{type(e).__name__}: {e}"[:200]})
    return checked, errors


def audit_rust():
    load1 = float(open("/proc/loadavg").read().split()[0])
    if load1 > 3.0:
        return {"status": "skipped_busy", "load1": load1}
    cw = subprocess.run(["systemctl", "is-active", "camp-worker"], capture_output=True, text=True, timeout=5).stdout.strip()
    if cw == "active":
        return {"status": "skipped_camp_worker"}
    cargo = "/root/.cargo/bin/cargo"
    if not Path(cargo).exists():
        return {"status": "skipped_no_cargo"}
    with tempfile.TemporaryDirectory(prefix="yp_code_audit_") as tmp:
        dst = Path(tmp)
        for item in ("Cargo.toml", "Cargo.lock", "build.rs", "src", "benches"):
            s = BASE / item
            if s.is_dir():
                shutil.copytree(s, dst / item)
            elif s.exists():
                shutil.copy2(s, dst / item)
        env = dict(os.environ, CARGO_TARGET_DIR="/root/yp_sandbox_cache/target_code_audit")
        try:
            r = subprocess.run(["nice", "-n", "19", cargo, "check", "--lib"], cwd=str(dst), env=env,
                               capture_output=True, text=True, timeout=600)
            errs = [ln for ln in r.stderr.splitlines() if ln.startswith("error")][:15]
            return {"status": "ok" if r.returncode == 0 else "failed", "returncode": r.returncode, "errors": errs}
        except subprocess.TimeoutExpired:
            return {"status": "timeout"}


def main():
    with_rust = "--with-rust" in sys.argv
    checked, errors = audit_python()
    doc = {
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "py_files_checked": checked,
        "py_errors": errors,
        "rust": audit_rust() if with_rust else {"status": "not_requested"},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=1))
    tmp.replace(OUT)
    print(json.dumps({"py_files_checked": checked, "py_errors": len(errors), "rust": doc["rust"]["status"]}))
    return 1 if errors or doc["rust"].get("status") == "failed" else 0


if __name__ == "__main__":
    sys.exit(main())
