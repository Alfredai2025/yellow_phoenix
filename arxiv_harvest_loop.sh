#!/bin/bash
# Auto-restart wrapper for arXiv metadata harvester
# Exits cleanly when metadata.py returns 0 (harvest complete).
# Restarts after 60s if metadata.py crashes (timeouts, SSL errors, etc.).

OUTFILE="/Users/mac/data/arxiv/arxiv-metadata-oai-2026-07-17.json.gz"
LOGFILE="/Users/mac/data/arxiv/harvest.log"
VENV="/Users/mac/yp_venv"
SCRIPT_DIR="/Users/mac/yellow_phoenix/arxiv-public-datasets"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Starting arxiv harvest loop" >> "$LOGFILE"

while true; do
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Launching metadata.py" >> "$LOGFILE"
    (
        source "$VENV/bin/activate"
        cd "$SCRIPT_DIR"
        python bin/metadata.py "$OUTFILE"
    ) >> "$LOGFILE" 2>&1
    EXIT_CODE=$?
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] metadata.py exited with code $EXIT_CODE" >> "$LOGFILE"

    if [ $EXIT_CODE -eq 0 ]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] Harvest finished successfully" >> "$LOGFILE"
        break
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Restarting in 60 seconds..." >> "$LOGFILE"
    sleep 60
done
