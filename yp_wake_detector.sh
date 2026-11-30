#!/bin/bash
# YP Wake Detector — survives sleep, fires on wake
YP_DIR="$HOME/yellow_phoenix"
STATE_FILE="$YP_DIR/.wake_detector_state"
ALERT="$YP_DIR/yp_wake_alert.sh"

last=0
[ -f "$STATE_FILE" ] && last=$(cat "$STATE_FILE")
now=$(date +%s)

# If gap > 5 min, we just woke from sleep
gap=$((now - last))
if [ "$last" -ne 0 ] && [ "$gap" -gt 300 ]; then
    "$ALERT"
fi

echo "$now" > "$STATE_FILE"
