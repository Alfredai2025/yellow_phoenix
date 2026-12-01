#!/usr/bin/env python3
"""
autopoiesis_full_server.py — FULL-BODY continuous run (R1, user word 2026-11-30 21:30 batch).
All 13 senses (the orchestrator's own list) + 5 of 7 hands:
  ON:  notify, database, experiment, auto_rewire (via Court+sandbox gates), throttle
  TIED until the E2 control probe finishes (~23:30): process (can kill python procs),
       rebuild_hnsw (CPU-hours + engine artifact) — untie on user word after.
Server-side harness; organism files untouched.
"""
import logging, signal, sys, threading, time
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))
(BASE / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.FileHandler(BASE / "logs" / "autopoiesis_smoke.log"), logging.StreamHandler()],
)
log = logging.getLogger("full_server")

from yp_autonomic.agent import AutonomicAgent
# the full sensor body (orchestrator.py's own list)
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
from yp_autonomic.sensors.metacognition import MetacognitionSensor
# hands (5 of 7 tonight)
from yp_autonomic.actuators import NotifyActuator, DatabaseActuator, ExperimentActuator, ProcessActuator
from yp_autonomic.actuators.auto_rewire import AutoRewireActuator
from yp_autonomic.actuators.rebuild_hnsw import RebuildHNSWActuator
from yp_autonomic.actuators.throttle import ThrottleActuator


def main() -> int:
    log.info("=" * 60)
    log.info("YP AUTOPOIESIS — FULL BODY AWAKENING (13 senses, 5/7 hands)")
    log.info("ALL 7 HANDS FREE (untied after E2 control, 2026-11-30 night)")
    log.info("=" * 60)
    sensors = [
        SystemHygieneSensor(), DatabaseHealthSensor(), ServiceHealthSensor(),
        ResourcePressureSensor(), EncoderDriftSensor(), ImprovementSensor(),
        SafetyGuardianSensor(), PreventionSensor(), GeometricHealthSensor(),
        GrowthSensor(), WiringHealthSensor(), ModuleDiscoverySensor(), QueryLoadSensor(),
        MetacognitionSensor(),
    ]
    actuators = {
        "notify": NotifyActuator(),
        "database": DatabaseActuator(),
        "experiment": ExperimentActuator(),
        "auto_rewire": AutoRewireActuator(),
        "throttle": ThrottleActuator(),
        "process": ProcessActuator(),
        "rebuild_hnsw": RebuildHNSWActuator(),
    }
    agent = AutonomicAgent(sensors=sensors, actuators=actuators)

    # 2026-11-30 calibrator adoption (orphan restored): SafetyAutoCalibrator
    # watches the organism's own process — CPU window + drift — via its logger.
    import os as _os
    try:
        from yp_autonomic.calibrator import SafetyAutoCalibrator
        _cal = SafetyAutoCalibrator(target_pid=_os.getpid())
        def _cal_loop():
            while True:
                try:
                    _cal.sample_cpu(); _cal._tick_drift()
                except Exception as _e:
                    log.warning("calibrator tick: %s", _e)
                time.sleep(30)
        threading.Thread(target=_cal_loop, daemon=True).start()
        log.info("SafetyAutoCalibrator adopted — watching self (pid %s)", _os.getpid())
    except Exception as _e:
        log.warning("calibrator adoption failed: %s", _e)

    def stop_after():
        time.sleep(365 * 24 * 3600)
        agent.stop()
    threading.Thread(target=stop_after, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: agent.stop())
    signal.signal(signal.SIGINT, lambda *_: agent.stop())

    try:
        agent.run()
    except Exception:
        log.exception("AGENT RUN CRASHED")
        return 1
    finally:
        try:
            for k, v in agent.status().items():
                log.info("  status %s: %s", k, v)
        except Exception:
            pass
    log.info("FULL RUN ENDED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
