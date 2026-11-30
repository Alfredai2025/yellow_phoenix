#!/bin/bash
SOAK_DIR="/Users/mac/yellow_phoenix"
LOG_DIR="$SOAK_DIR/logs"
mkdir -p "$LOG_DIR"

get_lid_state() {
    ioreg -r -k AppleClamshellState 2>/dev/null | grep -A 1 "AppleClamshellState" | grep -o "Yes\|No" | head -1
}

is_soak_running() {
    pgrep -f "soak_24h.py" > /dev/null 2>&1
}

start_soak() {
    cd "$SOAK_DIR"
    # ONLY start if nothing is running — never kill
    if ! is_soak_running; then
        nohup .venv/bin/python3 scripts/soak_24h.py >> "$LOG_DIR/soak_wrapper_$(date +%Y%m%d).log" 2>&1 &
        echo "$(date): Soak started (PID $(pgrep -f soak_24h.py | head -1))" >> "$LOG_DIR/soak_wrapper.log"
    fi
}

pause_soak() {
    pkill -STOP -f "soak_24h.py" 2>/dev/null
    echo "$(date): Lid closed — soak paused" >> "$LOG_DIR/soak_wrapper.log"
}

resume_soak() {
    pkill -CONT -f "soak_24h.py" 2>/dev/null
    echo "$(date): Lid open — soak resumed" >> "$LOG_DIR/soak_wrapper.log"
}

while true; do
    LID=$(get_lid_state)
    if [ "$LID" = "Yes" ]; then
        is_soak_running && pause_soak
    else
        if is_soak_running; then
            resume_soak
        else
            start_soak
        fi
    fi
    sleep 60
done
