"""
🔭 Safety Guardian Sensor
Detects dangerous operations: self-mod proposals, unauthorized patches.
"""
import os
import time
import logging
import py_compile
from pathlib import Path
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.safety_guardian")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class SafetyGuardianSensor(Sensor):
    name = "safety_guardian"
    interval_seconds = 60

    def __init__(self):
        self._watch_paths = [
            BASE_DIR / "yp_autonomic",
            BASE_DIR / "src",
        ]
        self._last_mtime: Dict[Path, float] = {}
        self._max_dangerous_findings = 3

    def sense(self) -> List[Dict[str, Any]]:
        findings = []
        findings.extend(self._check_unauthorized_changes())
        findings.extend(self._check_self_mod_proposals())
        findings.extend(self._check_dangerous_files())
        findings.extend(self._check_syntax_errors())
        return findings

    def _check_unauthorized_changes(self) -> List[Dict]:
        findings = []
        for watch_dir in self._watch_paths:
            if not watch_dir.exists():
                continue
            try:
                for f in watch_dir.rglob("*.py"):
                    if f.name.endswith("_new.py") or f.name.endswith("_patch.py"):
                        findings.append({
                            "severity": "CRITICAL",
                            "category": "security",
                            "type": "unauthorized_patch",
                            "message": f"Unauthorized patch file detected: {f}",
                            "target": str(f),
                            "auto_fixable": False,
                        })
            except Exception as e:
                logger.debug(f"Watch check failed for {watch_dir}: {e}")
        return findings

    def _check_self_mod_proposals(self) -> List[Dict]:
        findings = []
        proposals_dir = BASE_DIR / "data" / "self_mod_proposals"
        if not proposals_dir.exists():
            return findings
        try:
            for f in proposals_dir.iterdir():
                if f.suffix == ".json":
                    age_hours = (time.time() - f.stat().st_mtime) / 3600
                    if age_hours < 1:
                        findings.append({
                            "severity": "HIGH",
                            "category": "security",
                            "type": "self_mod_proposed",
                            "message": f"New self-mod proposal: {f.name} ({age_hours:.1f}h old)",
                            "target": str(f),
                            "auto_fixable": False,
                            "proposal_age_hours": round(age_hours, 1),
                        })
        except Exception as e:
            logger.debug(f"Self-mod check failed: {e}")
        return findings

    def _check_dangerous_files(self) -> List[Dict]:
        """Scan for dangerous patterns. Capped to avoid flooding."""
        findings = []
        dangerous_patterns = ["eval(", "exec(", "os.system(", "subprocess.call("]
        for watch_dir in self._watch_paths:
            if not watch_dir.exists():
                continue
            try:
                for f in watch_dir.rglob("*.py"):
                    if f.resolve() == Path(__file__).resolve():
                        continue  # never scan our own pattern list
                    try:
                        content = f.read_text()
                        for pattern in dangerous_patterns:
                            if pattern in content:
                                findings.append({
                                    "severity": "CRITICAL",
                                    "category": "security",
                                    "type": "dangerous_code",
                                    "message": f"Dangerous pattern '{pattern}' found in {f}",
                                    "target": str(f),
                                    "auto_fixable": False,
                                    "pattern": pattern,
                                })
                                if len(findings) >= self._max_dangerous_findings:
                                    return findings
                    except Exception:
                        pass
            except Exception as e:
                logger.debug(f"Dangerous file check failed: {e}")
        return findings

    def _check_syntax_errors(self) -> List[Dict]:
        """Check Python files for syntax errors (read-only, never modifies)."""
        findings = []
        for watch_dir in self._watch_paths:
            if not watch_dir.exists():
                continue
            try:
                for f in watch_dir.rglob("*.py"):
                    try:
                        py_compile.compile(str(f), doraise=True)
                    except py_compile.PyCompileError as e:
                        findings.append({
                            "severity": "CRITICAL",
                            "category": "security",
                            "type": "syntax_error",
                            "message": f"Syntax error in {f}: {e}",
                            "target": str(f),
                            "auto_fixable": False,
                            "error": str(e),
                        })
            except Exception as e:
                logger.debug(f"Syntax check failed for {watch_dir}: {e}")
        return findings
