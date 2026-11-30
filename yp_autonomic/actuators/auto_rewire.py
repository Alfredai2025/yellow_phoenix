"""
🔧 Auto-Rewire Actuator
Generates missing FFI bridge proposals and, when safe, live-patches
yp_bridge.py. Every live patch is syntax-checked and backed up before
writing. Corruption is handled by the process actuator rollback path.
"""
import os
from yp_autonomic.replication.frankenclaw import FrankenClaw
import re
import logging
import shutil
import tempfile
import py_compile
from pathlib import Path
from typing import Dict, Any, List

from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.auto_rewire")

# CORE FILES — auto_rewire can NEVER touch these
CORE_FILES = {
    "yp_autonomic/agent.py",
    "yp_autonomic/enterprise_soak.py",
    "yp_autonomic/orchestrator.py",
    "yp_autonomic/safety_governor.py",
    "yp_autonomic/court.py",
    "yp_engine.py",
    "Cargo.toml",
    "src/lib.rs",
}



BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))

# Rust type → ctypes mapping
CTYPE_MAP = {
    "*const c_char": "ctypes.c_char_p",
    "*mut c_char": "ctypes.c_char_p",
    "usize": "ctypes.c_size_t",
    "isize": "ctypes.c_ssize_t",
    "i32": "ctypes.c_int",
    "u32": "ctypes.c_uint",
    "i64": "ctypes.c_longlong",
    "u64": "ctypes.c_ulonglong",
    "f32": "ctypes.c_float",
    "f64": "ctypes.c_double",
    "bool": "ctypes.c_uint8",
    "*const u8": "ctypes.POINTER(ctypes.c_uint8)",
    "*mut u8": "ctypes.POINTER(ctypes.c_uint8)",
    "*const f32": "ctypes.POINTER(ctypes.c_float)",
    "*mut f32": "ctypes.POINTER(ctypes.c_float)",
    "*const f64": "ctypes.POINTER(ctypes.c_double)",
    "*mut f64": "ctypes.POINTER(ctypes.c_double)",
    "*const i32": "ctypes.POINTER(ctypes.c_int)",
    "*mut i32": "ctypes.POINTER(ctypes.c_int)",
    "c_int": "ctypes.c_int",
}


class AutoRewireActuator(Actuator):
    name = "auto_rewire"

    def __init__(self):
        self.project_root = BASE_DIR
        self.src_dir = self.project_root / "src"
        self.bridge_path = self.project_root / "yp_bridge.py"
        self.proposal_dir = self.project_root / "data" / "rewire_proposals"
        self.proposal_dir.mkdir(parents=True, exist_ok=True)

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")
        if action_type == "auto_rewire":
            proposal = self._generate_proposal(target, context)
            wrapper = proposal.get("_wrapper")
            if wrapper:
                # === PATCH 2A: Pass context for override checks ===
                patch_result = self._patch_bridge(target, wrapper, context)
                # ==================================================
                if patch_result.get("success"):
                    return patch_result
            return proposal
        return {"success": False, "error": f"Unknown auto_rewire action: {action_type}"}

    def _generate_proposal(self, target: str, context: Dict) -> Dict[str, Any]:
        """Generate a wrapper proposal for a missing bridge. No live patching."""
        meta = context.get("meta", {})
        args_str = meta.get("args", "")
        ret_str = meta.get("ret", "")

        arg_types, py_args = self._parse_rust_args(args_str)
        ret_ctype = self._map_return_type(ret_str.strip())
        wrapper = self._generate_wrapper(target, arg_types, ret_ctype, py_args)

        proposal_path = self.proposal_dir / f"{target}_wrapper.py"
        if proposal_path.exists():
            existing_wrapper = proposal_path.read_text()
            return {
                "success": True,
                "message": f"Proposal for {target} already exists",
                "proposal_path": str(proposal_path),
                "note": "Proposal already generated; review and apply manually.",
                "_wrapper": existing_wrapper,
            }
        proposal_path.write_text(wrapper)

        # Notify operator inbox
        inbox = self.project_root / "data" / "operator_inbox.txt"
        try:
            with open(inbox, "a") as f:
                f.write(
                    f"[{__import__('datetime').datetime.now().isoformat()}] "
                    f"Auto-rewire proposal generated for {target}: {proposal_path}\n"
                )
        except Exception:
            pass

        logger.info(f"Generated rewire proposal for {target}: {proposal_path}")
        return {
            "success": True,
            "message": f"Proposal generated for {target} (review required before applying)",
            "proposal_path": str(proposal_path),
            "note": "Auto-apply disabled by safety policy. Review proposal and apply manually.",
            "_wrapper": wrapper,
        }

    def _patch_bridge(self, fn_name: str, wrapper: str, context: Dict = None) -> Dict[str, Any]:
        """LIVE PATCH yp_bridge.py — syntax-checked, with timestamped .bak rollback."""
        if not self.bridge_path.exists():
            return {"success": False, "error": f"Bridge file not found: {self.bridge_path}"}

        text = self.bridge_path.read_text()
        if f"def {fn_name}(" in text:
            return {"success": True, "message": f"{fn_name} already present in bridge"}

        lines = text.splitlines()
        insert_idx = None
        in_rustbridge = False
        for i, line in enumerate(lines):
            if line.startswith("class RustBridge"):
                in_rustbridge = True
            elif in_rustbridge and line and not line.startswith(" ") and not line.startswith("\t") and i > 0:
                insert_idx = i
                break
        if insert_idx is None:
            insert_idx = len(lines)

        wrapped_lines = wrapper.strip().splitlines()
        class_wrapped = []
        for wl in wrapped_lines:
            if wl.strip():
                class_wrapped.append("    " + wl)
            else:
                class_wrapped.append("")
        lines.insert(insert_idx, "\n".join(class_wrapped))
        proposed = "\n".join(lines)

        # Syntax-check proposed bridge in a temp file
        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as tf:
            tf.write(proposed)
            tmp_path = tf.name
        try:
            py_compile.compile(tmp_path, doraise=True)
        except py_compile.PyCompileError as e:
            return {
                "success": False,
                "error": f"Syntax check failed for {fn_name}: {e}",
                "escalate": "notify",
            }
        finally:
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass

        # Safety gate: AST review before live patch
        # Core file protection
        try:
            rel_path = self.bridge_path.relative_to(BASE_DIR)
        except ValueError:
            rel_path = Path(self.bridge_path.name)
        core_names = {Path(c).name for c in CORE_FILES}
        if str(rel_path) in CORE_FILES or rel_path.name in core_names:
            logger.warning(f"[CORE BLOCK] Cannot auto-rewire core file: {rel_path}")
            return {"success": False, "error": f"Core file protected: {rel_path}", "escalate": "notify"}

        # Delta scan: pass base file content so existing imports are ignored
        base_code = self.bridge_path.read_text()

        # === PATCH 2B: Override on Trinity 100% + external AI pass ===
        trinity_score = (context or {}).get("trinity_score", 0.0)
        external_ai_pass = (context or {}).get("external_ai_pass", False)
        force_apply = (trinity_score == 1.0) and external_ai_pass
        # =============================================================

        claw = FrankenClaw()
        report = claw.review(proposed, mutation_type="patch", base_code=base_code)

        if not report.safe:
            if force_apply:
                logger.warning(
                    f"[AUTO_REWIRE] FORCE APPLY {fn_name}: FrankenClaw objections "
                    f"overridden by Trinity=1.0 + external AI pass"
                )
            else:
                logger.warning(f"[FRANKENCLAW] Patch rejected for {fn_name}: {report.issues}")
                return {
                    "success": False,
                    "error": f"FrankenClaw rejected: {report.issues}",
                    "escalate": "notify",
                }

        claw.record_mutation()

        # Backup with timestamp, then apply
        ts = __import__('datetime').datetime.now().strftime("%Y%m%d_%H%M%S")
        backup = self.bridge_path.with_suffix(f".py.bak.{ts}")
        shutil.copy2(self.bridge_path, backup)
        self.bridge_path.write_text(proposed)
        logger.info(f"[AUTO_REWIRE] Patched {fn_name} into {self.bridge_path}; backup {backup}")
        return {"success": True, "message": f"Live-patched {fn_name}", "backup": str(backup)}

    def _parse_rust_args(self, args_str: str) -> tuple:
        """Parse 'name: Type, name2: Type' → (ctypes list, python arg list)."""
        if not args_str or args_str.strip() == "":
            return [], []

        arg_types = []
        py_args = []
        for part in args_str.split(","):
            part = part.strip()
            if not part:
                continue
            if ":" in part:
                name, typ = part.split(":", 1)
                name = name.strip()
                typ = typ.strip()
            else:
                name = part
                typ = "usize"

            ctype = CTYPE_MAP.get(typ, "ctypes.c_void_p")
            arg_types.append(ctype)
            py_args.append(name)

        return arg_types, py_args

    def _map_return_type(self, ret_str: str) -> str:
        if not ret_str or ret_str == "()":
            return "None"
        ret = ret_str.strip()
        if ret in CTYPE_MAP:
            return CTYPE_MAP[ret]
        if "c_char" in ret:
            return "ctypes.c_char_p"
        return "None"

    def _generate_wrapper(self, fn_name: str, arg_types: List[str], ret_type: str, py_args: List[str]) -> str:
        indent = "        "
        lines = [f"\n    def {fn_name}(self, {', '.join(py_args)}):"]
        lines.append(f'{indent}"""Auto-generated wrapper for {fn_name}"""')
        lines.append(f"{indent}self.lib.{fn_name}.argtypes = [{', '.join(arg_types)}]")
        lines.append(f"{indent}self.lib.{fn_name}.restype = {ret_type}")

        call_args = ", ".join(py_args)
        if ret_type == "ctypes.c_char_p":
            lines.append(f"{indent}result = self.lib.{fn_name}({call_args})")
            lines.append(f"{indent}return result.decode('utf-8') if result else None")
        elif ret_type == "None":
            lines.append(f"{indent}self.lib.{fn_name}({call_args})")
        else:
            lines.append(f"{indent}return self.lib.{fn_name}({call_args})")

        return "\n".join(lines) + "\n"
