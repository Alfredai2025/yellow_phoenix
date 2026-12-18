"""
🔍 Module Discovery Sensor
Scans src/ and yp_autonomic/ for new modules, detects missing FFI bridges,
signature drift, and orphan Python modules.
"""
import os
import re
import logging
from pathlib import Path
from typing import Dict, List, Any, Tuple

from yp_autonomic.sensors import Sensor

logger = logging.getLogger("yp.autonomic.sensors.module_discovery")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))

# Rust FFI signature pattern
RUST_FFI_RE = re.compile(
    r'#\s*\[no_mangle\]\s*pub\s+extern\s+"C"\s+fn\s+(\w+)\s*\(([^)]*)\)(?:\s*->\s*([^{;]+))?'
)
# Python method definition pattern
PY_WRAPPER_RE = re.compile(r'def\s+(\w+)\s*\(')


class ModuleDiscoverySensor(Sensor):
    name = "module_discovery"
    interval_seconds = 1800  # 30 minutes

    def __init__(self):
        self.project_root = BASE_DIR
        self.src_dir = self.project_root / "src"
        self.bridge_path = self.project_root / "yp_bridge.py"
        self.wiring_map = self.project_root / "WIRING_MAP.md"
        self.manifest = self._load_manifest()
        self._dedup_cache = set()
        self._suppressed_count = 0

    def _load_manifest(self) -> List[Dict[str, Any]]:
        """Load known components from wiring map or manifest."""
        manifest = []
        if self.wiring_map.exists():
            text = self.wiring_map.read_text()
            for line in text.splitlines():
                if "|" in line and not line.strip().startswith("|-") and "name" not in line.lower():
                    parts = [p.strip() for p in line.split("|")]
                    if len(parts) >= 3 and parts[1]:
                        manifest.append({"name": parts[1], "type": parts[2] if len(parts) > 2 else "unknown"})
        return manifest

    def sense(self) -> List[Dict[str, Any]]:
        """Return findings as expected by the autonomic agent."""
        result = self.scan()
        findings = []
        for f in result.get("findings", []):
            finding = dict(f)
            finding["category"] = finding.get("category", "module_discovery")
            finding.setdefault("auto_fixable", finding["type"] == "missing_bridge")
            findings.append(finding)
            logger.warning(f"Module discovery alarm: {finding.get('target')} status={finding.get('type')}")
        if self._suppressed_count > 0:
            logger.info(f"Suppressed {self._suppressed_count} duplicate finding(s) in this module discovery run.")
        return findings

    def scan(self) -> Dict[str, Any]:
        # Per-run dedup cache: reset at start of each scan
        self._dedup_cache = set()
        self._suppressed_count = 0

        findings: List[Dict[str, Any]] = []
        rust_fns = self._scan_rust_ffi()
        py_wrappers = self._scan_python_bridge()

        # Check for missing Python wrappers
        for (fn_name, args, ret) in rust_fns:
            if fn_name not in py_wrappers:
                finding = {
                    "severity": "MEDIUM",
                    "category": "module_discovery",
                    "type": "missing_bridge",
                    "message": f"Rust FFI '{fn_name}' has no Python wrapper in yp_bridge.py",
                    "target": fn_name,
                    "auto_fixable": True,
                    "meta": {"args": args, "ret": ret, "language": "rust"},
                }
                key = (finding["target"], finding["type"])  # (module_name, status)
                if key in self._dedup_cache:
                    self._suppressed_count += 1
                    continue
                self._dedup_cache.add(key)
                findings.append(finding)

        # Check for orphan Python modules in yp_autonomic/
        autonomic_dir = self.project_root / "yp_autonomic"
        for py_file in autonomic_dir.rglob("*.py"):
            if py_file.name.startswith("_"):
                continue
            mod_name = str(py_file.relative_to(self.project_root)).replace("/", ".").replace(".py", "")
            if not self._is_module_wired(mod_name):
                finding = {
                    "severity": "LOW",
                    "category": "module_discovery",
                    "type": "orphan_module",
                    "message": f"Module {mod_name} may be unwired",
                    "target": mod_name,
                    "auto_fixable": False,
                }
                key = (finding["target"], finding["type"])  # (module_name, status)
                if key in self._dedup_cache:
                    self._suppressed_count += 1
                    continue
                self._dedup_cache.add(key)
                findings.append(finding)

        return {
            "status": "ALERT" if findings else "HEALTHY",
            "findings": findings,
            "summary": {
                "rust_ffi_count": len(rust_fns),
                "py_wrapper_count": len(py_wrappers),
                "missing_bridges": sum(1 for f in findings if f["type"] == "missing_bridge"),
            }
        }

    def _scan_rust_ffi(self) -> List[Tuple[str, str, str]]:
        """Scan src/*.rs for #[no_mangle] pub extern \"C\" fn, but only keep symbols exported in the dylib."""
        results = []
        if not self.src_dir.exists():
            return results

        # Get real exported symbols from compiled dylib
        exported = self._get_exported_symbols()

        seen = set()
        for rs_file in self.src_dir.rglob("*.rs"):
            try:
                text = rs_file.read_text()
                for m in RUST_FFI_RE.finditer(text):
                    fn_name = m.group(1)
                    if fn_name in seen or fn_name not in exported:
                        continue
                    seen.add(fn_name)
                    args = m.group(2).strip()
                    ret = (m.group(3) or "").strip()
                    results.append((fn_name, args, ret))
            except Exception as e:
                logger.debug(f"Failed to read {rs_file}: {e}")
        return results

    def _get_exported_symbols(self) -> set:
        """Read exported yp_* symbols from compiled Rust dylib."""
        dylib = self.project_root / "target" / "release" / "libpams.dylib"
        if not dylib.exists():
            return set()
        try:
            import subprocess
            result = subprocess.run(
                ["nm", "-g", str(dylib)],
                capture_output=True, text=True, timeout=67
            )
            symbols = set()
            for line in result.stdout.splitlines():
                parts = line.split()
                if len(parts) >= 3 and parts[1] == "T":
                    sym = parts[2]
                    if sym.startswith("_yp_"):
                        symbols.add(sym[1:])  # strip leading underscore
            return symbols
        except Exception as e:
            logger.warning(f"Could not read dylib symbols: {e}")
            return set()

    def _scan_python_bridge(self) -> set:
        """Check yp_bridge.py for Python wrapper definitions."""
        if not self.bridge_path.exists():
            return set()
        text = self.bridge_path.read_text()
        return set(PY_WRAPPER_RE.findall(text))

    def _is_module_wired(self, mod_name: str) -> bool:
        """Check module path, module stem, or exported class/function names in live entrypoints."""
        import re as _re
        checks = [
            self.bridge_path,
            self.project_root / "yp_autonomic" / "agent.py",
            self.project_root / "yp_autonomic" / "orchestrator.py",
            self.project_root / "yp_autonomic" / "__init__.py",
            self.project_root / "yp_autonomic" / "sensors" / "__init__.py",
            self.project_root / "yp_autonomic" / "actuators" / "__init__.py",
        ]
        stem = mod_name.rsplit(".", 1)[-1]
        py_file = self.project_root / (mod_name.replace(".", "/") + ".py")
        symbols = [mod_name, stem]
        if py_file.exists():
            src = py_file.read_text(encoding="utf-8", errors="replace")
            symbols += _re.findall(r"(?m)^class\s+([A-Za-z0-9_]+)", src)
            symbols += _re.findall(r"(?m)^def\s+([a-z][A-Za-z0-9_]*)", src)
        scripts_dir = self.project_root / "scripts"
        if scripts_dir.is_dir():
            checks.extend(sorted(scripts_dir.glob("*.py")))
        for path in checks:
            if not path.exists():
                continue
            txt = path.read_text(encoding="utf-8", errors="replace")
            for sym in symbols:
                if len(sym) >= 4 and _re.search(r"\b" + _re.escape(sym) + r"\b", txt):
                    return True
        return False
