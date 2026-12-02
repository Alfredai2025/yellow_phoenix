"""
🪞 Hardware Self-Awareness — Yellow's living self-image (2026-12-02, user word
"build it"; refinement: not first-boot-only — hardware gets UPGRADED).

Profile the body (CPU/RAM/disk/GPU/OS/probes), keep the profile on disk,
diff on every check, remember every body in hardware_history.jsonl, and
announce changes loudly. Consumers (senses, engine autotune, the VIBE
wrapper's per-machine tuning) read data/hardware_profile.json.
"""
import json
import os
import platform
import shutil
import subprocess
import time
from pathlib import Path

BASE = Path(os.getenv("YP_BASE_DIR", str(Path.home() / "yellow_phoenix")))
PROFILE_PATH = BASE / "data" / "hardware_profile.json"
HISTORY_PATH = BASE / "data" / "hardware_history.jsonl"


def _sh(cmd, timeout=5):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception:
        return ""


def profile():
    """Snapshot of the current body. Cheap (~50ms), safe on any OS."""
    p = {
        "ts": int(time.time()),
        "hostname": platform.node(),
        "os": platform.system(),
        "os_release": platform.release(),
        "arch": platform.machine(),
        "cpu_cores": os.cpu_count(),
        "cpu_model": "unknown",
        "cpu_flags": [],
        "mem_total_mb": 0,
        "disk_total_gb": 0,
        "gpu": [],
        "probes": {},
    }
    # CPU model + flags (Linux /proc, Mac sysctl)
    try:
        if os.path.exists("/proc/cpuinfo"):
            for line in open("/proc/cpuinfo", encoding="utf-8", errors="replace"):
                if line.startswith("model name") and p["cpu_model"] == "unknown":
                    p["cpu_model"] = line.split(":", 1)[1].strip()
                if line.startswith("flags"):
                    flags = line.split(":", 1)[1].split()
                    p["cpu_flags"] = [f for f in ("avx2", "avx512f", "avx512bw", "fma") if f in flags]
                    break
        elif shutil.which("sysctl"):
            p["cpu_model"] = _sh(["sysctl", "-n", "machdep.cpu.brand_string"]).strip() or "unknown"
            fl = _sh(["sysctl", "-n", "machdep.cpu.features"]).lower().split()
            p["cpu_flags"] = [f for f in ("avx2", "avx512f", "fma") if f in fl]
    except Exception:
        pass
    # RAM
    try:
        if os.path.exists("/proc/meminfo"):
            for line in open("/proc/meminfo"):
                if line.startswith("MemTotal"):
                    p["mem_total_mb"] = int(line.split()[1]) // 1024
                    break
        elif shutil.which("sysctl"):
            p["mem_total_mb"] = int(_sh(["sysctl", "-n", "hw.memsize"]).strip() or 0) // (1024 * 1024)
    except Exception:
        pass
    # Disk (root volume)
    try:
        p["disk_total_gb"] = shutil.disk_usage("/").total // (1024 ** 3)
    except Exception:
        pass
    # GPU
    try:
        if shutil.which("nvidia-smi"):
            out = _sh(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"])
            p["gpu"] = [l.strip() for l in out.splitlines() if l.strip()]
        elif os.path.exists("/sys/class/drm"):
            cards = [d for d in os.listdir("/sys/class/drm") if d.startswith("card") and "-" not in d]
            p["gpu"] = ["drm:" + c for c in cards]
        elif platform.system() == "Darwin":
            p["gpu"] = ["apple-silicon-integrated"]
    except Exception:
        pass
    # Probes available on this body (senses consult these)
    p["probes"] = {
        "pmset": bool(shutil.which("pmset")),
        "lid": os.path.exists("/proc/acpi/button/lid") or bool(shutil.which("ioreg")),
        "thermal_sysfs": os.path.exists("/sys/class/thermal"),
        "nvidia_smi": bool(shutil.which("nvidia-smi")),
    }
    return p


def load_stored():
    try:
        return json.loads(PROFILE_PATH.read_text())
    except Exception:
        return None


def save(p):
    PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = PROFILE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(p, indent=1))
    os.replace(tmp, PROFILE_PATH)


def diff(old, new):
    """Human-readable body changes (ignores ts/hostname noise fields)."""
    if not old:
        return ["first self-image on this body"]
    changes = []
    fields = {
        "hostname": "machine", "os": "OS", "os_release": "kernel",
        "cpu_model": "CPU", "cpu_cores": "CPU cores", "mem_total_mb": "RAM (MB)",
        "disk_total_gb": "disk (GB)",
    }
    for k, label in fields.items():
        if old.get(k) != new.get(k):
            changes.append(f"{label}: {old.get(k)} -> {new.get(k)}")
    if old.get("cpu_flags") != new.get("cpu_flags"):
        changes.append(f"CPU features: {old.get('cpu_flags')} -> {new.get('cpu_flags')}")
    if old.get("gpu") != new.get("gpu"):
        changes.append(f"GPU: {old.get('gpu')} -> {new.get('gpu')}")
    if old.get("probes") != new.get("probes"):
        op, np_ = old.get("probes", {}), new.get("probes", {})
        for k in sorted(set(op) | set(np_)):
            if op.get(k) != np_.get(k):
                changes.append(f"probe {k}: {'present' if op.get(k) else 'absent'} -> {'present' if np_.get(k) else 'absent'}")
    return changes


def check_and_react():
    """Profile now, diff vs stored, record + return (profile, changes).
    History is append-only — the organism's embodied autobiography."""
    now = profile()
    old = load_stored()
    changes = diff(old, now)
    if changes:
        save(now)
        try:
            with open(HISTORY_PATH, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ts": now["ts"], "changes": changes, "profile": now}) + "\n")
        except Exception:
            pass
    elif old is None:
        save(now)
    return now, changes
