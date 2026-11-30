import os, time, json, logging, psutil
from datetime import datetime, timezone
from pathlib import Path
from collections import deque

logger = logging.getLogger("yp.autonomic.calibrator")

class SafetyAutoCalibrator:
    def __init__(self, target_pid=None, cpu_window_sec=30.0, cpu_threshold_high=50.0,
                 cpu_threshold_warn=10.0, tick_interval_target=60.0, tick_drift_max=10.0,
                 throttle_backoff=2.0, throttle_max=300.0,
                 alert_log="events/calibrator_alerts.log",
                 state_log="sensors/calibrator_state.json"):
        self.target_pid = target_pid or os.getpid()
        self.cpu_window_sec = cpu_window_sec
        self.cpu_threshold_high = cpu_threshold_high
        self.cpu_threshold_warn = cpu_threshold_warn
        self.tick_interval_target = tick_interval_target
        self.tick_drift_max = tick_drift_max
        self.throttle_backoff = throttle_backoff
        self.throttle_max = throttle_max
        self.alert_log = alert_log
        self.state_log = state_log
        self._cpu_samples = deque(maxlen=20)
        self._tick_times = deque(maxlen=10)
        self._sensor_burn = {}
        self._disabled_sensors = set()
        self._throttle_factor = 1.0
        self._last_alert_time = 0.0
        self._alert_cooldown = 60.0
        Path(self.alert_log).parent.mkdir(parents=True, exist_ok=True)
        Path(self.state_log).parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"Calibrator initialized for PID {self.target_pid}")

    def sample_cpu(self):
        try:
            return psutil.Process(self.target_pid).cpu_percent(interval=0.1)
        except Exception:
            return 0.0

    def _avg_cpu(self):
        if not self._cpu_samples:
            return 0.0
        cutoff = time.time() - self.cpu_window_sec
        samples = [cpu for t, cpu in self._cpu_samples if t > cutoff]
        return sum(samples) / max(len(samples), 1)

    def _tick_drift(self):
        if len(self._tick_times) < 2:
            return 0.0
        intervals = [self._tick_times[i] - self._tick_times[i-1]
                     for i in range(1, len(self._tick_times))]
        return abs(sum(intervals) / len(intervals) - self.tick_interval_target)

    def _alert(self, alert_type, message):
        now = time.time()
        if now - self._last_alert_time < self._alert_cooldown:
            return
        self._last_alert_time = now
        entry = {
            "iso": datetime.now(timezone.utc).isoformat(),
            "type": alert_type,
            "message": message,
            "pid": self.target_pid,
        }
        with open(self.alert_log, "a") as f:
            f.write(json.dumps(entry) + "\n")
        logger.warning(f"[CALIBRATOR ALERT] {alert_type}: {message}")

    def _write_state(self, tick, avg_cpu, tick_drift, action, burners):
        state = {
            "tick": tick,
            "avg_cpu_30s": round(avg_cpu, 2),
            "tick_drift_sec": round(tick_drift, 2),
            "throttle_factor": round(self._throttle_factor, 2),
            "disabled_sensors": list(self._disabled_sensors),
            "burn_candidates": burners,
            "last_action": action,
            "timestamp": time.time(),
        }
        with open(self.state_log, "w") as f:
            json.dump(state, f, indent=2)

    def record_tick(self, tick, sensor_scores, elapsed_sec):
        now = time.time()
        cpu = self.sample_cpu()
        self._cpu_samples.append((now, cpu))
        self._tick_times.append(now)
        avg_cpu = self._avg_cpu()
        tick_drift = self._tick_drift()
        burners = [name for name, score in sensor_scores.items() if score == 0.0]
        action = "nominal"
        if avg_cpu > self.cpu_threshold_high:
            self._throttle_factor = min(
                self._throttle_factor * self.throttle_backoff,
                self.throttle_max / self.tick_interval_target)
            action = f"THROTTLE x{self._throttle_factor:.1f}"
            self._alert("THERMAL_BURN",
                        f"CPU {avg_cpu:.1f}% > {self.cpu_threshold_high}%. {action}")
        elif avg_cpu > self.cpu_threshold_warn:
            action = "WARM"
            self._alert("THERMAL_WARN",
                        f"CPU {avg_cpu:.1f}% > {self.cpu_threshold_warn}%")
        for name, score in sensor_scores.items():
            if score == 0.0 and name not in self._disabled_sensors:
                self._sensor_burn.setdefault(name, []).append(now)
                recent_zeros = sum(1 for t in self._sensor_burn[name] if now - t < 180)
                if recent_zeros >= 3:
                    self._disabled_sensors.add(name)
                    action = f"DISABLED_SENSOR:{name}"
                    self._alert("SENSOR_BURN",
                                f"Sensor {name} disabled after 3 zero-scores")
            else:
                self._sensor_burn.pop(name, None)
        if tick_drift > self.tick_drift_max:
            action = "TICK_DRIFT"
            self._alert("TICK_DRIFT",
                        f"Tick interval {tick_drift:.1f}s vs target {self.tick_interval_target}s")
        self._write_state(tick, avg_cpu, tick_drift, action, burners)
        return self._throttle_factor

    def get_sleep_interval(self, base_interval):
        return min(base_interval * self._throttle_factor, self.throttle_max)

    def is_sensor_disabled(self, name):
        return name in self._disabled_sensors

    def status(self):
        return {
            "avg_cpu_30s": round(self._avg_cpu(), 2),
            "throttle_factor": round(self._throttle_factor, 2),
            "disabled_sensors": list(self._disabled_sensors),
            "tick_drift_sec": round(self._tick_drift(), 2),
        }
