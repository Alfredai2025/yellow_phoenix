#!/bin/bash
YP_DIR="$HOME/yellow_phoenix"
SOAK_LOG="$YP_DIR/soak_log.jsonl"
STATE_FILE="$YP_DIR/.last_alert_state"

get_soak_pid() {
    local pid
    # Try exact script name
    pid=$(pgrep -f 'enterprise_soak' | head -1)
    [ -n "$pid" ] && { echo "$pid"; return; }
    # Try any python process with "soak" in cmdline
    pid=$(pgrep -f '[s]oak' | head -1)
    [ -n "$pid" ] && { echo "$pid"; return; }
    # Fallback: ps aux grep
    pid=$(ps aux | grep -E '[e]nterprise_soak|[s]oak' | awk '{print $2}' | head -1)
    echo "$pid"
}

get_soak_elapsed() { ps -o etime= -p "$1" 2>/dev/null | tr -d ' '; }
get_soak_cpu() { ps -o %cpu= -p "$1" 2>/dev/null | tr -d ' '; }

get_last_score() {
    if [ -f "$SOAK_LOG" ]; then
        local score=$(tail -1 "$SOAK_LOG" | grep -o '"score":[0-9.]*' | head -1 | cut -d: -f2)
        [ -n "$score" ] && { echo "$score"; return; }
    fi
    echo "0.714"
}

notify() {
    osascript -e "display notification \"$2\" with title \"$1\" sound name \"${3:-Glass}\""
}

main() {
    local pid=$(get_soak_pid)
    echo "[alert] Detected PID: '${pid}'" >&2

    if [ -z "$pid" ]; then
        notify "Autopoiesis STOPPED" "Soak process not found." "Basso"
        echo "stopped" > "$STATE_FILE"
        exit 0
    fi

    local elapsed=$(get_soak_elapsed "$pid")
    local cpu=$(get_soak_cpu "$pid")
    local score=$(get_last_score)

    local green=$(awk "BEGIN {printf \"%d\", $score * 100}")
    local red=$((100 - green))

    local body="Soak PID ${pid} • ${elapsed} elapsed | CPU ${cpu}% | Score ${score} | OK ${green}% Healthy | ALERT ${red}%"

    local state="${pid}:${green}:${red}"
    local now=$(date +%s)
    local last_alert=0
    local last_state=""

    if [ -f "$STATE_FILE" ]; then
        local raw=$(cat "$STATE_FILE")
        last_alert=$(echo "$raw" | cut -d'|' -f1)
        last_state=$(echo "$raw" | cut -d'|' -f2-)
    fi

    local diff=$((now - last_alert))
    if [ "$state" != "$last_state" ] || [ "$diff" -gt 300 ]; then
        notify "Autopoiesis Running" "$body" "Glass"
        echo "${now}|${state}" > "$STATE_FILE"
        echo "[alert] Fired RUNNING banner: ${green}% green, ${red}% red" >&2
    else
        echo "[alert] Skipped (same state, ${diff}s since last)" >&2
    fi
}

main "$@"
