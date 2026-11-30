#!/usr/bin/env python3
"""
autopoiesis_smoke_server.py — first server breath of the Yellow autopoiesis.

Server-side harness (new file, 2026-11-29): mirrors the organism's own
scripts/run_autonomic.py calling pattern EXACTLY, but with NOTIFY-ONLY actuators
(observe → decide → report; never touches processes/databases). The organism's
files are untouched and byte-identical to the Mac foundation.

Usage:  .venv/bin/python autopoiesis_smoke_server.py [minutes]   (default 30)
Stop:   kill <pid> (SIGTERM) or Ctrl-C — agent.stop() is called cleanly.
Log:    logs/autopoiesis_smoke.log  +  data/operator_inbox.txt (notify actuator)
"""
import logging
import signal
import sys
import threading
import time
from pathlib import Path

BASE = Path(__file__).parent
sys.path.insert(0, str(BASE))

(BASE / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(name)-30s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.FileHandler(BASE / "logs" / "autopoiesis_smoke.log"),
        logging.StreamHandler(),
    ],
)
log = logging.getLogger("smoke_server")

from yp_autonomic.agent import AutonomicAgent
from yp_autonomic.sensors.system_hygiene import SystemHygieneSensor
from yp_autonomic.sensors.database_health import DatabaseHealthSensor
from yp_autonomic.sensors.service_health import ServiceHealthSensor
from yp_autonomic.sensors.resource_pressure import ResourcePressureSensor
from yp_autonomic.actuators import NotifyActuator


def main() -> int:
    minutes = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    log.info("=" * 60)
    log.info("YP AUTOPOIESIS — SERVER FIRST BREATH (observe-only)")
    log.info("duration=%d min | actuators=notify-only | cage enforced by wrapper", minutes)
    log.info("=" * 60)

    sensors = [
        SystemHygieneSensor(),
        DatabaseHealthSensor(),
        ServiceHealthSensor(),
        ResourcePressureSensor(),
    ]
    actuators = {"notify": NotifyActuator()}  # NO process/database actuation on the campaign box
    agent = AutonomicAgent(sensors=sensors, actuators=actuators)

    def stop_after():
        time.sleep(minutes * 60)
        log.info("time limit reached — stopping agent")
        agent.stop()

    threading.Thread(target=stop_after, daemon=True).start()
    signal.signal(signal.SIGTERM, lambda *_: agent.stop())
    signal.signal(signal.SIGINT, lambda *_: agent.stop())

    t0 = time.time()
    try:
        agent.run()
    except Exception:
        log.exception("AGENT RUN CRASHED")
        return 1
    finally:
        mins = (time.time() - t0) / 60
        log.info("agent loop ended after %.1f min", mins)
        try:
            for k, v in agent.status().items():
                log.info("  status %s: %s", k, v)
        except Exception:
            log.exception("status() failed")
        inbox = BASE / "data" / "operator_inbox.txt"
        if inbox.exists():
            lines = inbox.read_text().strip().split("\n")
            log.info("operator inbox: %d notification(s); last 5:", len(lines))
            for line in lines[-5:]:
                log.info("  📨 %s", line)
    log.info("SMOKE COMPLETE")
    return 0


if __name__ == "__main__":
    sys.exit(main())
