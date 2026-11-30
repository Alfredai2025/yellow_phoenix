
"""Promoter — atomic promotion of validated mutations.

Renames directories atomically to swap in a tested clone.
Rollback-capable with < 5 second restore.
"""
import os
import time
import shutil
from pathlib import Path

class Promoter:
    """Atomic system promotion with instant rollback."""

    def __init__(self, production_dir: str | None = None):
        self.prod = Path(production_dir) if production_dir else Path.home() / "yellow_phoenix"
        self.prev = self.prod.parent / (self.prod.name + "_previous")
        self.failed = self.prod.parent / (self.prod.name + "_failed")

    def snapshot_state(self) -> dict:
        """Record pre-promotion state."""
        tag = f"pre-promotion-{int(time.time())}"
        flag = self.prod / "data" / "promotion_in_progress.flag"
        flag.write_text(tag)
        return {"tag": tag, "timestamp": time.time()}

    def promote(self, sandbox_dir: Path) -> bool:
        """Atomically swap sandbox into production."""
        try:
            # 1. Archive current production
            if self.prev.exists():
                shutil.rmtree(self.prev)
            self.prod.rename(self.prev)

            # 2. Promote sandbox
            sandbox.rename(self.prod)

            # 3. Mark complete
            (self.prod / "data" / "promotion_complete.flag").write_text(str(time.time()))
            (self.prod / "data" / "promotion_in_progress.flag").unlink(missing_ok=True)
            return True
        except Exception as e:
            # Emergency rollback
            self.rollback()
            return False

    def rollback(self) -> bool:
        """Restore previous production instance."""
        try:
            if self.prod.exists():
                if self.failed.exists():
                    shutil.rmtree(self.failed)
                self.prod.rename(self.failed)
            if self.prev.exists():
                self.prev.rename(self.prod)
            (self.prod / "data" / "rollback_complete.flag").write_text(str(time.time()))
            return True
        except Exception:
            return False

    def check_rollback_trigger(self) -> bool:
        """Check if rollback should fire."""
        triggers = [
            self.prod / "data" / "rollback_now.flag",
            self.prod / "data" / "kill_switch.flag",
        ]
        return any(t.exists() for t in triggers)
