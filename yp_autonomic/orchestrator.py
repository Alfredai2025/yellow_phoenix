"""
🎛️ Yellow Phoenix Autonomic Orchestrator
Bootstrap, PID management, signal handling, lifecycle.
"""
import os
import sys
import signal
import logging
import argparse
from pathlib import Path
from typing import Dict, Any

logger = logging.getLogger("yp.autonomic.orchestrator")

BASE_DIR = Path(os.getenv("YP_BASE_DIR", "/Users/mac/yellow_phoenix"))
PID_FILE = BASE_DIR / ".pid_yp_autonomic"


class AutonomicOrchestrator:
    """Manages the autonomic agent lifecycle."""

    def __init__(self):
        self.agent = None
        self._shutdown_handlers_installed = False

    def _install_signal_handlers(self):
        if self._shutdown_handlers_installed:
            return
        signal.signal(signal.SIGTERM, self._handle_signal)
        signal.signal(signal.SIGINT, self._handle_signal)
        self._shutdown_handlers_installed = True
        logger.info("Signal handlers installed (SIGTERM, SIGINT)")

    def _handle_signal(self, signum, frame):
        sig_name = signal.Signals(signum).name
        logger.info(f"Received {sig_name}, shutting down...")
        if self.agent:
            self.agent.stop()

    def start(self, agent):
        """Start the autonomic agent with full lifecycle management."""
        self.agent = agent
        self._install_signal_handlers()

        if PID_FILE.exists():
            try:
                old_pid = int(PID_FILE.read_text().strip())
                if old_pid == os.getpid():
                    logger.info("PID file points to current process; continuing startup")
                else:
                    try:
                        os.kill(old_pid, 0)
                        logger.error(f"Another autonomic agent is already running (PID: {old_pid})")
                        print(f"Error: Autonomic agent already running (PID: {old_pid})")
                        print(f"Use: .venv/bin/python3 -m yp_autonomic.orchestrator stop")
                        return 1
                    except ProcessLookupError:
                        logger.warning(f"Stale PID file found ({old_pid}), removing")
                        PID_FILE.unlink()
            except Exception:
                PID_FILE.unlink(missing_ok=True)

        logger.info("=" * 60)
        logger.info("🧠 YP AUTONOMIC ORCHESTRATOR STARTING")
        logger.info("=" * 60)

        try:
            agent.run()
        except Exception as e:
            logger.exception(f"Agent crashed: {e}")
            return 1
        return 0

    def stop(self):
        """Stop a running autonomic agent."""
        if not PID_FILE.exists():
            print("Autonomic agent not running")
            return 0
        try:
            pid = int(PID_FILE.read_text().strip())
            os.kill(pid, signal.SIGTERM)
            print(f"Stop signal sent to autonomic agent (PID: {pid})")
            return 0
        except ProcessLookupError:
            print("Process not found, removing stale PID file")
            PID_FILE.unlink(missing_ok=True)
            return 0
        except Exception as e:
            print(f"Failed to stop: {e}")
            return 1

    def status(self) -> Dict[str, Any]:
        """Check if agent is running."""
        if not PID_FILE.exists():
            return {"running": False, "pid": None, "message": "Not running"}
        try:
            pid = int(PID_FILE.read_text().strip())
            os.kill(pid, 0)
            return {"running": True, "pid": pid, "message": f"Running (PID: {pid})"}
        except (ProcessLookupError, ValueError):
            return {"running": False, "pid": None, "message": "Stale PID file"}


def main():
    import os as _os
    _logdir = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "logs")
    _os.makedirs(_logdir, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(_os.path.join(_logdir, "autopoiesis_smoke.log")),
                  logging.StreamHandler()],
    )
    parser = argparse.ArgumentParser(description="YP Autonomic Orchestrator")
    parser.add_argument("action", choices=["start", "stop", "status"])
    args = parser.parse_args()

    orch = AutonomicOrchestrator()

    if args.action == "start":
        from yp_autonomic.agent import AutonomicAgent
        from yp_autonomic.sensors.system_hygiene import SystemHygieneSensor
        from yp_autonomic.sensors.database_health import DatabaseHealthSensor
        from yp_autonomic.sensors.service_health import ServiceHealthSensor
        from yp_autonomic.sensors.resource_pressure import ResourcePressureSensor
        from yp_autonomic.sensors.encoder_drift import EncoderDriftSensor
        from yp_autonomic.sensors.improvement import ImprovementSensor
        from yp_autonomic.sensors.safety_guardian import SafetyGuardianSensor
        from yp_autonomic.sensors.prevention import PreventionSensor
        from yp_autonomic.sensors.geometric_health import GeometricHealthSensor
        from yp_autonomic.sensors.growth import GrowthSensor
        from yp_autonomic.sensors.wiring_health import WiringHealthSensor
        from yp_autonomic.sensors.module_discovery import ModuleDiscoverySensor
        from yp_autonomic.sensors.query_load import QueryLoadSensor
        from yp_autonomic.sensors.metacognition import MetacognitionSensor  # 2026-12-01 (server-Kimi design)
        from yp_autonomic.sensors.hardware import HardwareSense  # 2026-12-02 (user word "build it")
        from yp_autonomic.sensors.curiosity_drive import CuriosityDriveSensor  # 2026-12-14 (HB32 wired)
        from yp_autonomic.actuators import ProcessActuator, DatabaseActuator, NotifyActuator, ExperimentActuator
        from yp_autonomic.actuators.auto_rewire import AutoRewireActuator
        from yp_autonomic.actuators.rebuild_hnsw import RebuildHNSWActuator
        from yp_autonomic.actuators.throttle import ThrottleActuator

        sensors = [
            SystemHygieneSensor(), DatabaseHealthSensor(), ServiceHealthSensor(), ResourcePressureSensor(),
            EncoderDriftSensor(), ImprovementSensor(), SafetyGuardianSensor(), PreventionSensor(),
            GeometricHealthSensor(), GrowthSensor(), WiringHealthSensor(), ModuleDiscoverySensor(),
            QueryLoadSensor(), MetacognitionSensor(), HardwareSense(), CuriosityDriveSensor(),
        ]
        actuators = {
            "process": ProcessActuator(),
            "database": DatabaseActuator(),
            "notify": NotifyActuator(),
            "experiment": ExperimentActuator(),
            "auto_rewire": AutoRewireActuator(),
            "rebuild_hnsw": RebuildHNSWActuator(),
            "throttle": ThrottleActuator(),
        }
        agent = AutonomicAgent(sensors=sensors, actuators=actuators)
        # 2026-12-01 calibrator adoption (from the retired scaffold harness)
        try:
            import threading, time as _t
            from yp_autonomic.calibrator import SafetyAutoCalibrator
            _cal = SafetyAutoCalibrator(target_pid=os.getpid())
            def _cal_loop():
                while True:
                    try:
                        _cal.sample_cpu(); _cal._tick_drift()
                    except Exception as _e:
                        logger.warning(f"calibrator tick: {_e}")
                    _t.sleep(30)
            threading.Thread(target=_cal_loop, daemon=True).start()
            logger.info(f"SafetyAutoCalibrator adopted (pid {os.getpid()})")
        except Exception as _e:
            logger.warning(f"calibrator adoption failed: {_e}")
        sys.exit(orch.start(agent))
    elif args.action == "stop":
        sys.exit(orch.stop())
    elif args.action == "status":
        status = orch.status()
        print(status["message"])
        sys.exit(0 if status["running"] else 1)


if __name__ == "__main__":
    main()
