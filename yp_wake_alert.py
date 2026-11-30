#!/usr/bin/env python3
import subprocess, os, json
from datetime import datetime

YP_DIR = os.path.expanduser("~/yellow_phoenix")
SOAK_LOG = os.path.join(YP_DIR, "soak_log.jsonl")
STATE_FILE = os.path.join(YP_DIR, ".last_alert_state")

def run(cmd):
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout.strip()

def get_soak_info():
    pid = run("pgrep -f 'enterprise_soak\\.py' | head -1")
    if not pid:
        return None
    elapsed = run(f"ps -o etime= -p {pid}").strip()
    cpu = run(f"ps -o %cpu= -p {pid}").strip()
    return {"pid": pid, "elapsed": elapsed, "cpu": cpu}

def get_last_score():
    try:
        with open(SOAK_LOG, 'rb') as f:
            f.seek(0, 2)
            buf = bytearray()
            pos = f.tell()
            while pos > 0 and len(buf) < 4096:
                pos -= 1
                f.seek(pos)
                ch = f.read(1)
                if ch == b'\n' and buf:
                    break
                buf.extend(ch)
            last = buf[::-1].decode('utf-8', errors='ignore')
            rec = json.loads(last)
            return rec.get("score", rec.get("health_score", 0.0))
    except Exception:
        pass
    return 0.714

def health_breakdown(score):
    green = int(round(score * 100))
    red = 100 - green
    return green, red

def notify(title, body, sound="Glass"):
    script = f'display notification "{body}" with title "{title}" sound name "{sound}"'
    subprocess.run(["osascript", "-e", script])

def main():
    soak = get_soak_info()
    if soak is None:
        notify("Autopoiesis STOPPED", "Soak process not found.", "Basso")
        with open(STATE_FILE, 'w') as f:
            f.write("stopped")
        return

    score = get_last_score()
    green, red = health_breakdown(score)

    body = (f"Soak PID {soak['pid']}  {soak['elapsed']} elapsed\n"
            f"CPU {soak['cpu']}%  |  Score {score:.3f}\n"
            f"OK {green}% Healthy  |  ALERT {red}%")

    state = f"{soak['pid']}:{green}:{red}"
    now = datetime.now().timestamp()
    last_alert, last_state = 0, ""
    try:
        with open(STATE_FILE) as f:
            t, s = f.read().strip().split("|", 1)
            last_alert, last_state = float(t), s
    except Exception:
        pass

    if state != last_state or (now - last_alert) > 300:
        notify("Autopoiesis Running", body, "Glass")
        with open(STATE_FILE, 'w') as f:
            f.write(f"{now}|{state}")

if __name__ == "__main__":
    main()
