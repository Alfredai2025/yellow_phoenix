#!/bin/bash
# boot_resume.sh — LaunchAgent target (RunAtLoad). After a reboot/crash, if
# the overnight queue was armed but interrupted, finish it automatically.
sleep 60   # let the system settle after login
FLAG=/Users/mac/yellow_phoenix/data/.chain_armed
[ -f "$FLAG" ] || exit 0
pgrep -f "chain_after_bge_v2|chain_tail|chain_resume|build_index_10m" >/dev/null && exit 0
nohup bash /Users/mac/yellow_phoenix/scripts/chain_resume.sh >> /tmp/chain_after_bge.log 2>&1 &
