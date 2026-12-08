#!/bin/bash
# master_switch.sh off|on|status — the organism's master switch (user law 2026-12-08).
# Covers EVERY yp-* unit (services + timers); refusal is mechanical (ConditionPathExists).
MARKER=/root/yellow_phoenix/MASTER_OFF
svcs=$(ls /etc/systemd/system/yp-*.service 2>/dev/null | xargs -n1 basename 2>/dev/null | sed "s/.service//")
tmrs=$(ls /etc/systemd/system/yp-*.timer 2>/dev/null | xargs -n1 basename 2>/dev/null)
case "$1" in
  off)
    touch "$MARKER"
    for u in $svcs $tmrs; do systemctl stop "$u" 2>/dev/null; done
    for pid in $(pgrep -f "corpus_fingerprint|yp_autonomic.orchestrator|curiosity_engine"); do kill -STOP $pid 2>/dev/null; done
    echo "MASTER OFF — marker set; $(echo $svcs $tmrs | wc -w) yp units stopped; stragglers frozen."
    echo "Acceptance is mechanical: systemd refuses to start ANY yp unit while $MARKER exists (bootguard included)."
    ;;
  on)
    rm -f "$MARKER"
    for pid in $(pgrep -f "corpus_fingerprint|yp_autonomic.orchestrator|curiosity_engine"); do kill -CONT $pid 2>/dev/null; done
    for u in $svcs; do systemctl start "$u" 2>/dev/null; done
    sleep 12
    echo "MASTER ON — marker cleared; organ: $(systemctl is-active yp-autopoiesis yp-brain yp-command 2>/dev/null | tr '\n' ' ')"
    ;;
  status)
    if [ -f "$MARKER" ]; then echo "MASTER OFF (organism asleep by ruling)"; else echo "MASTER ON (organism free)"; fi
    systemctl is-active $svcs 2>/dev/null | tr '\n' ' '; echo
    ;;
  *) echo "usage: master_switch.sh off|on|status"; exit 1;;
esac
