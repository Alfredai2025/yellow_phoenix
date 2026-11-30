"""Power mode — the autopoiesis cycle's master gate.

03-ref pattern (sandbox/autopoiesis/power_modes.py). One clean check at
cycle entry: PAUSED gates the full autopoiesis cycle. Env override
YP_POWER_MODE for the harness. Default HIGH = today's behavior, zero
regression.
"""
import os
from enum import Enum


class PowerMode(Enum):
    HIGH = "high"
    LOW = "low"
    PAUSED = "paused"

    @property
    def label(self) -> str:
        return self.value

    def __str__(self) -> str:
        return self.value


_current = PowerMode(os.environ.get("YP_POWER_MODE", "high").lower())


def get_power_mode() -> PowerMode:
    return _current


def set_power_mode(mode) -> PowerMode:
    global _current
    if isinstance(mode, str):
        mode = PowerMode(mode.lower())
    _current = mode
    return _current


def autopoiesis_allowed() -> bool:
    """The one clean check at cycle entry."""
    return _current is not PowerMode.PAUSED
