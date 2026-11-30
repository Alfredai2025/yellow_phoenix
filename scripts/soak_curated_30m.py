#!/usr/bin/env python3
"""
🧠 YP CURATED 30-MIN SOAK — full brain, safe hands.

Built per ruling (2026-09-24). Modeled on run_autonomic.py's phase4_test.
SENSORS: all 13 (read-only watchers, copied from orchestrator.py).
ACTUATORS: notify + throttle only, plus the agent's __init__-auto-registered
benign set (thermal_sleep, release_memory, cool, clean_disk).
NEVER constructed: process, database, experiment, auto_rewire, rebuild_hnsw.
HARD CAP: auto-stop at 1800s.

Known write paths (unchanged from approved recon + declared throttle config):
  PID file (.pid_yp_autonomic), event archive (yp_autonomic/audit/ jsonl),
  data/operator_inbox.txt, data/soak_throttle.json (only if throttle fires).
Zero modifications to existing files.
"""
import sys
import time
import logging
import os
from pathlib import Path

BASE = Path(__file__).parent.parent
sys.path.insert(0, str(BASE))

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
from yp_autonomic.actuators import NotifyActuator
from yp_autonomic.actuators.throttle import ThrottleActuator

SOAK_SECONDS = int(os.environ.get("SOAK_SECONDS", "1800"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)


def curated_soak():
    print("\n" + "=" * 60)
    print("🧠 YP CURATED 30-MIN SOAK — FULL BRAIN, SAFE HANDS")
    print("=" * 60 + "\n")

    sensors = [
        SystemHygieneSensor(),
        DatabaseHealthSensor(),
        ServiceHealthSensor(),
        ResourcePressureSensor(),
        EncoderDriftSensor(),
        ImprovementSensor(),
        SafetyGuardianSensor(),
        PreventionSensor(),
        GeometricHealthSensor(),
        GrowthSensor(),
        WiringHealthSensor(),
        ModuleDiscoverySensor(),
        QueryLoadSensor(),
    ]
    actuators = {
        "notify": NotifyActuator(),
        "throttle": ThrottleActuator(),
    }

    agent = AutonomicAgent(sensors=sensors, actuators=actuators)

    def stop_after():
        time.sleep(SOAK_SECONDS)
        print("\n🛑 Soak complete (1800s) — stopping agent...")
        agent.stop()

    stopper = __import__("threading").Thread(target=stop_after, daemon=True)
    stopper.start()

    try:
        agent.run()
    except KeyboardInterrupt:
        print("\n⚠️  Interrupted by user")
        agent.stop()

    print("\n" + "=" * 60)
    print("📊 FINAL STATUS")
    print("=" * 60)
    status = agent.status()
    for k, v in status.items():
        print(f"  {k}: {v}")

    inbox = BASE / "data" / "operator_inbox.txt"
    if inbox.exists():
        lines = inbox.read_text().strip().split("\n")
        print(f"\n  📨 Operator inbox tail (last 5 of {len(lines)}):")
        for line in lines[-5:]:
            print(f"    {line}")

    print("\n✅ CURATED SOAK COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(curated_soak())
