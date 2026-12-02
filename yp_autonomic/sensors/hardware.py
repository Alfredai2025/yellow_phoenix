"""
🪞 Hardware Sense — the organism's body self-awareness (15th sense).
2026-12-02, user word "build it" + refinement: LIVING self-image (hardware
gets upgraded), not a first-boot certificate.

Hourly: profile the body, diff vs the stored self-image. On any change:
record to hardware_history.jsonl (append-only), push to the operator, and
emit a finding so the organism's own ledger/Court see it. The profile file
(data/hardware_profile.json) is the shared self-image that senses, the
engine autotune, and the VIBE wrapper's per-machine tuning consult.
"""
import logging
import subprocess
from typing import Dict, List, Any

from yp_autonomic.sensors import Sensor
from yp_autonomic.hardware_profile import check_and_react

logger = logging.getLogger("yp.autonomic.sensors.hardware")


class HardwareSense(Sensor):
    name = "hardware"
    interval_seconds = 3600  # hourly pulse; boot covered by the first cycle

    def __init__(self):
        self._first = True

    def sense(self) -> List[Dict[str, Any]]:
        try:
            prof, changes = check_and_react()
        except Exception as e:
            logger.warning(f"hardware self-check failed: {e}")
            return []
        findings = []
        if changes:
            msg = "; ".join(changes)[:300]
            logger.warning(f"[HARDWARE] body changed: {msg}")
            try:
                subprocess.run(
                    ["/root/yp_notify.sh", "🪞 my body changed",
                     f"{msg} — self-image updated; dials/autotune should re-check."],
                    timeout=20, capture_output=True)
            except Exception:
                pass
            findings.append({
                "severity": "MEDIUM",
                "category": "hardware",
                "type": "hardware_change",
                "message": f"body change detected: {msg}",
            })
        elif self._first:
            logger.info(
                f"[HARDWARE] self-image: {prof.get('cpu_model', '?')[:60]}, "
                f"{prof.get('cpu_cores')} cores, {prof.get('mem_total_mb')}MB, "
                f"flags={prof.get('cpu_flags')}, gpu={prof.get('gpu')}")
        self._first = False
        return findings
