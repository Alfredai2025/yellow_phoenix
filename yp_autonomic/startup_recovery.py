"""
🛡️ Startup Recovery
Checks if last session ended badly and enters safe mode if needed.
"""
import os
import time
import logging
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger("yp.autonomic.startup_recovery")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
SAFE_MODE_FLAG = BASE_DIR / ".safe_mode"
LAST_SESSION_LOG = BASE_DIR / "logs" / "last_session.log"


class StartupRecovery:
    """Detects boot failures and manages safe mode."""

    def __init__(self):
        self._boot_time = time.time()

    def check_and_recover(self) -> Dict[str, Any]:
        """Check if previous session crashed and decide safe mode."""
        report = {"status": "normal", "rolled_back": []}

        if SAFE_MODE_FLAG.exists():
            report["status"] = "safe_mode"
            report["reason"] = "Safe mode flag present"
            logger.critical("🚨 SAFE MODE ACTIVE — autonomic self-modification DISABLED")
            return report

        if LAST_SESSION_LOG.exists():
            try:
                content = LAST_SESSION_LOG.read_text().strip()
                if "Goodbye" not in content:
                    report["status"] = "recovered"
                    report["reason"] = "Last session did not shut down cleanly"
                    logger.warning(f"🛡️ Last session was unclean: {content[-200:]}")
            except Exception:
                pass

        try:
            LAST_SESSION_LOG.parent.mkdir(parents=True, exist_ok=True)
            LAST_SESSION_LOG.write_text(f"Booted at {self._boot_time}\n")
        except Exception:
            pass

        return report

    def enter_safe_mode(self, reason: str = "operator"):
        """Manually enter safe mode."""
        SAFE_MODE_FLAG.write_text(f"Safe mode entered at {time.time()}. Reason: {reason}")
        logger.critical(f"🚨 Safe mode entered: {reason}")

    def exit_safe_mode(self):
        """Exit safe mode."""
        if SAFE_MODE_FLAG.exists():
            SAFE_MODE_FLAG.unlink()
            logger.info("✅ Safe mode exited")

    def is_safe_mode(self) -> bool:
        return SAFE_MODE_FLAG.exists()
