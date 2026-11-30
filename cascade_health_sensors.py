
# ── GEOMETRIC STRUCTURE: CASCADE HEALTH SENSOR ──
def sensor_cascade_health(self):
    """Returns 0.0–1.0 score based on geometric structure vault distribution."""
    if not hasattr(self, '_engine') or not getattr(self._engine, '_holo_cascade_ptr', None):
        return 0.5
    bridge = self._engine.rust
    ptr = self._engine._holo_cascade_ptr
    n_mirrors = bridge.holo_cascade_len(ptr)
    n_vaults = bridge.holo_cascade_vaults(ptr)
    if n_vaults == 0:
        return 0.5
    density = n_mirrors / n_vaults
    if 2 <= density <= 20:
        return 0.95
    elif 1 <= density < 2:
        return 0.7
    elif 20 < density <= 100:
        return 0.6
    elif density < 1:
        return 0.3
    else:
        return 0.2

# ── GEOMETRIC STRUCTURE: CASCADE MAINTENANCE ACTUATOR ──
def actuator_cascade_maintenance(self, force=False):
    """Trigger gravity + auto-tune when cascade fragmentation is poor."""
    if not hasattr(self, '_engine') or not getattr(self._engine, '_holo_cascade_ptr', None):
        return False, "No cascade"
    health = self.sensor_cascade_health()
    if force or health < 0.5:
        try:
            ok, msg = self._engine.cascade_rebalance(force=force)
            new_health = self.sensor_cascade_health()
            return ok, f"{msg} | health {health:.2f} -> {new_health:.2f}"
        except Exception as e:
            return False, f"Cascade rebalance failed: {e}"
    return True, f"Cascade healthy ({health:.2f}) — no action"
