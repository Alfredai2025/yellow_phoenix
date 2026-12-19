#!/usr/bin/env python3
"""token_cap_watch.py — 30-minute phone + email reminder when Yellow's LLM token cap is hit.

User word (2026-12-14): "if tokens expire i want a message and email every30 mins notify me".
Runs every 5 min via yp-token-watch.timer (stdlib only). When daily OR monthly tokens reach
the llm_consult ceiling, sends BOTH email (Resend) + phone push (ntfy) via /root/yp_notify.sh
immediately on expiry and then every 30 minutes until the cap resets or is raised. Sends one
all-clear notice when budget is restored.
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))

from yp_autonomic import llm_consult as lc  # noqa: E402

STATE_PATH = ROOT / "data" / "token_cap_watch.json"
AUDIT_LOG = ROOT / "data" / "reading_room" / "audit.log"
REMIND_EVERY_S = 30 * 60


def _load() -> dict:
    if STATE_PATH.exists():
        try:
            return json.loads(STATE_PATH.read_text())
        except Exception:
            pass
    return {}


def _save(st: dict):
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE_PATH)


def _notify(subject: str, body: str) -> bool:
    try:
        r = subprocess.run(["/root/yp_notify.sh", subject, body],
                           capture_output=True, text=True, timeout=60)
        out = (r.stdout or "") + (r.stderr or "")
        ok = "NOTIFIED" in out and "PUSHED" in out
        print(f"[{'OK' if ok else 'PARTIAL'}] {subject} -> {out.strip()}", flush=True)
        return ok
    except Exception as e:
        print(f"[FAIL] notify: {e!r}", flush=True)
        return False


def _audit(action: str, reason: str):
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a") as f:
            f.write(json.dumps({"action": action, "reason": reason[:500],
                                "source": "token_cap_watch", "severity": "WARNING",
                                "ts": time.strftime("%Y-%m-%dT%H:%M:%S")}) + "\n")
    except Exception:
        pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", action="store_true", help="send one test email+push now (does not alter state)")
    args = ap.parse_args()

    day_used = lc._day_tokens()
    mon_used = lc._month_tokens()
    day_cap = lc.DAILY_TOKEN_CAP
    mon_cap = lc.MONTHLY_TOKEN_CAP
    st = _load()

    if args.test:
        _notify(
            "✅ Yellow token-cap 30-min alerts ARMED (test)",
            f"Test alert from ssnodes. If Yellow hits a token ceiling, you will get an email + phone push "
            f"immediately and every 30 minutes until it resets.\n\n"
            f"Right now: today {day_used:,}/{day_cap:,} tokens · month {mon_used:,}/{mon_cap:,} tokens.",
        )
        return

    daily_hit = day_used >= day_cap
    monthly_hit = mon_used >= mon_cap
    now = time.time()

    if daily_hit or monthly_hit:
        kind = "MONTHLY" if monthly_hit else "DAILY"
        used, cap = (mon_used, mon_cap) if monthly_hit else (day_used, day_cap)
        last = float(st.get("last_alert_ts", 0))
        if not st.get("alerting") or now - last >= REMIND_EVERY_S:
            reset_note = ("Monthly cap resets on the 1st of next month (UTC)."
                          if monthly_hit else
                          "Daily cap resets at 00:00 UTC (08:00 CST).")
            subject = f"⚠️ Yellow {kind} token cap reached ({used:,}/{cap:,}) — paused"
            body = (
                f"Yellow's LLM {kind.lower()} token budget is exhausted ({used:,} / {cap:,} tokens).\n\n"
                f"Paused: thought loop, study/rival-paper extraction, and Scientist Sandbox LLM drafting.\n"
                f"Still running: non-LLM reflexes, immune system, dead-man switch, and any active sandbox benchmark.\n\n"
                f"{reset_note}\n"
                f"Today's usage: {day_used:,}/{day_cap:,} · Month: {mon_used:,}/{mon_cap:,}.\n"
                f"You will get a reminder every 30 minutes until the budget resets or you raise the cap."
            )
            if _notify(subject, body):
                st.update({"alerting": True, "last_alert_ts": now, "kind": kind,
                           "alert_count": int(st.get("alert_count", 0)) + 1})
                _save(st)
                _audit("TOKEN_CAP_ALERT", f"{kind} cap {used}/{cap} — reminder #{st['alert_count']} sent (email+push)")
    else:
        if st.get("alerting"):
            _notify(
                "✅ Yellow token budget restored — resuming",
                f"The {st.get('kind', 'LLM')} token cap is no longer blocking Yellow.\n"
                f"Today: {day_used:,}/{day_cap:,} · Month: {mon_used:,}/{mon_cap:,}.\n"
                f"Study, thought loop, and the Scientist Sandbox are resuming automatically.",
            )
            _audit("TOKEN_CAP_RESTORED", f"usage now {day_used}/{day_cap} daily, {mon_used}/{mon_cap} monthly")
        st.update({"alerting": False, "last_alert_ts": 0})
        _save(st)


if __name__ == "__main__":
    main()
