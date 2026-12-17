"""
🔧 Process Actuator
Kill stale processes, restart Flask API, clean temp files.
"""
import os
import time
import signal
import shutil
import logging
import importlib
import subprocess
from pathlib import Path
from typing import Dict, Any

from yp_autonomic.actuators import Actuator

logger = logging.getLogger("yp.autonomic.actuators.process")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))


class ProcessActuator(Actuator):
    name = "process"

    _backoff: Dict[tuple, float] = {}
    BACKOFF_SECONDS = 300

    def _is_backed_off(self, target: str, action_type: str) -> tuple[bool, str]:
        key = (target, action_type)
        last_fail = self._backoff.get(key)
        if last_fail:
            elapsed = time.time() - last_fail
            if elapsed < self.BACKOFF_SECONDS:
                remaining = int(self.BACKOFF_SECONDS - elapsed)
                return True, f"Backed off: {remaining}s remaining"
        return False, ""

    def _record_backoff(self, target: str, action_type: str):
        self._backoff[(target, action_type)] = time.time()

    def execute(self, target: str, context: Dict[str, Any]) -> Dict[str, Any]:
        action_type = context.get("action_type", "unknown")

        if action_type == "kill":
            return self._kill_processes(target, context)
        elif action_type == "restart":
            backed_off, reason = self._is_backed_off(target, action_type)
            if backed_off:
                return {"success": False, "error": reason, "before_state": {"target": target}, "after_state": {}}
            result = self._restart_service(target, context)
            if not result.get("success"):
                self._record_backoff(target, action_type)
            return result
        elif action_type == "clean":
            return self._clean_stale_files(target, context)
        elif action_type == "halt_ingestion":
            return self._halt_ingestion(target, context)
        elif action_type == "restart_bridge":
            return self._restart_bridge(target, context)
        else:
            return {"success": False, "error": f"Unknown process action: {action_type}"}

    def _kill_processes(self, target: str, context: Dict) -> Dict[str, Any]:
        pids = [int(p) for p in target.split(",") if p.strip().isdigit()]
        killed = []
        failed = []
        for pid in pids:
            try:
                os.kill(pid, signal.SIGTERM)
                time.sleep(0.5)
                os.kill(pid, signal.SIGKILL)
                killed.append(pid)
            except ProcessLookupError:
                killed.append(pid)
            except Exception as e2:
                failed.append((pid, str(e2)))
        return {
            "success": len(failed) == 0,
            "killed": killed,
            "failed": failed,
            "before_state": {"pids_alive": pids},
            "after_state": {"pids_killed": killed, "pids_failed": [f[0] for f in failed]},
        }

    def _restart_service(self, target: str, context: Dict) -> Dict[str, Any]:
        before = {"target": target, "status": "unknown"}
        after = {}

        # Fix A (2026-12-17): never pkill systemd-managed flask_api.py + spawn an unsupervised orphan.
        # Restart via systemd (yp-portal.service owns flask_api.py on :5001) and verify /health == 200.
        if target in ("flask_api:5001", "api_down", "api_unresponsive", "yp-portal", "yp-portal.service"):
            try:
                unit = "yp-portal.service"
                r = subprocess.run(["systemctl", "restart", unit], capture_output=True, text=True, timeout=30)
                if r.returncode != 0:
                    return {"success": False, "error": f"systemctl restart {unit} rc={r.returncode}: {r.stderr[:160]}", "before_state": before, "after_state": after}
                import urllib.request
                healthy = False
                for _ in range(30):
                    time.sleep(2)
                    try:
                        with urllib.request.urlopen("http://127.0.0.1:5001/health", timeout=2) as resp:
                            if resp.status == 200:
                                healthy = True
                                break
                    except Exception:
                        pass
                after = {"service": unit, "health_200": healthy}
                if healthy:
                    return {"success": True, "before_state": before, "after_state": after}
                return {"success": False, "error": f"{unit} restarted but :5001/health not 200 after 60s", "before_state": before, "after_state": after}
            except Exception as e:
                return {"success": False, "error": str(e), "before_state": before, "after_state": after}

        # Fix A guard: generic yp-*.service restart via systemd; refuse sensor/no-op targets cleanly.
        if target.startswith("yp-") and target.endswith(".service"):
            try:
                r = subprocess.run(["systemctl", "restart", target], capture_output=True, text=True, timeout=30)
                ok = r.returncode == 0 and subprocess.run(["systemctl", "is-active", target], capture_output=True, text=True, timeout=5).stdout.strip() == "active"
                return {"success": ok, "before_state": before, "after_state": {"unit": target, "active": ok}, **({} if ok else {"error": r.stderr[:160]})}
            except Exception as e:
                return {"success": False, "error": str(e), "before_state": before, "after_state": after}
        if target != "yp_engine":
            return {"success": False, "error": f"Refused restart on non-service target: {target}", "before_state": before, "after_state": after}

        if target == "yp_engine":
            try:
                subprocess.run(["pkill", "-f", "yp_engine.py"], capture_output=True, text=True, timeout=5)
                time.sleep(1)
                engine_script = BASE_DIR / "yp_engine.py"
                if engine_script.exists():
                    log_file = BASE_DIR / "logs" / "yp_engine_restart.log"
                    log_file.parent.mkdir(parents=True, exist_ok=True)
                    proc = subprocess.Popen(
                        [str(BASE_DIR / ".venv" / "bin" / "python3"), str(engine_script)],
                        stdout=open(log_file, "a"),
                        stderr=subprocess.STDOUT,
                        cwd=str(BASE_DIR),
                        start_new_session=True,
                    )
                    after = {"service": "yp_engine", "pid": proc.pid, "log": str(log_file)}
                    return {"success": True, "before_state": before, "after_state": after}
                else:
                    return {"success": False, "error": f"Engine script not found: {engine_script}", "before_state": before, "after_state": after}
            except Exception as e:
                return {"success": False, "error": str(e), "before_state": before, "after_state": after}

        return {"success": False, "error": f"No restart handler for target: {target}", "before_state": before, "after_state": after}

    def _clean_stale_files(self, target: str, context: Dict) -> Dict[str, Any]:
        cleaned = []
        failed = []
        for path_str in target.split(","):
            p = Path(path_str.strip())
            try:
                if p.exists():
                    if p.is_file():
                        p.unlink()
                        cleaned.append(str(p))
                    elif p.is_dir():
                        import shutil
                        shutil.rmtree(p)
                        cleaned.append(str(p))
            except Exception as e:
                failed.append((str(p), str(e)))
        return {
            "success": len(failed) == 0,
            "cleaned": cleaned,
            "failed": failed,
        }

    def _halt_ingestion(self, target: str, context: Dict) -> Dict[str, Any]:
        try:
            flag_path = BASE_DIR / ".halt_ingestion"
            flag_path.write_text(f"Halted at {time.time()} by autonomic")
            return {
                "success": True,
                "message": f"Ingestion halted. Remove {flag_path} to resume.",
                "flag_path": str(flag_path),
            }
        except Exception as e:
            return {"success": False, "error": str(e)}

    def _restart_bridge(self, target: str, context: Dict) -> Dict[str, Any]:
        """Enterprise: reload a Python bridge module to recover dead FFI.
        Auto-rollback yp_bridge.py from the latest timestamped backup if a
        previous auto-rewire left it with a SyntaxError.
        """
        bridge_path = BASE_DIR / "yp_bridge.py"
        try:
            import yp_bridge  # noqa: F401
        except SyntaxError as e:
            logger.error(f"yp_bridge.py corrupted: {e}")
            backups = sorted(bridge_path.parent.glob("yp_bridge.py.bak.*"), reverse=True)
            if backups:
                shutil.copy2(backups[0], bridge_path)
                logger.info(f"Restored yp_bridge.py from {backups[0]}")
                return {"success": True, "message": f"Restored yp_bridge.py from {backups[0]}", "action": "rollback"}
            return {"success": False, "error": "yp_bridge.py corrupted and no .bak found", "escalate": "notify"}
        except Exception:
            pass

        bridge_map = {
            "yp_bridge": "yp_bridge",
            "binary_hnsw": "yp_bridge",
            "tensor_spectral": "yp_bridge",
            "crystal": "yp_bridge",
            "hologram": "yp_bridge",
            "direct_hash": "yp_bridge",
            "cheat_sheet": "yp_bridge",
            "unified_all": "yp_bridge",
            "ffi_flat": "yp_bridge",
            "ism": "yp_bridge",
        }
        mod_name = bridge_map.get(target, "yp_bridge")
        try:
            mod = importlib.import_module(mod_name)
            importlib.reload(mod)
            from yp_autonomic.circuit_breaker import REGISTRY
            REGISTRY.reset(target)
            return {"success": True, "message": f"Reloaded bridge {target} via module {mod_name}, breaker reset"}
        except Exception as e:
            return {"success": False, "error": str(e), "escalate": "regenerate_stub"}
