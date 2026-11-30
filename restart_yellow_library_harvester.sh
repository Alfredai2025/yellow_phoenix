#!/bin/bash
# Restart Yellow Phoenix library harvester on the droplet.
# Uses SSH config Host 'droplet'.

set -e

DROPLET_HOST="droplet"
DROPLET_DIR="/root/harvest"
LOCAL_SCRIPT="yellow_library_harvester.py"

echo "[$(date)] Restarting Yellow library harvester on ${DROPLET_HOST}..."

# 1. Ensure droplet dirs exist
ssh "${DROPLET_HOST}" "mkdir -p ${DROPLET_DIR}/yellow_library/{pdfs,text,meta} && mkdir -p ${DROPLET_DIR}/logs"

# 2. Stop any running harvester
ssh "${DROPLET_HOST}" "pkill -f yellow_library_harvester.py || true"
sleep 2

# 3. Copy harvester script to droplet
scp "${LOCAL_SCRIPT}" "${DROPLET_HOST}:${DROPLET_DIR}/${LOCAL_SCRIPT}"

# 4. Start harvester with nohup
ssh "${DROPLET_HOST}" "cd ${DROPLET_DIR} && nohup python3 ${LOCAL_SCRIPT} > logs/yellow_library_harvester.log 2>&1 &"

# 5. Verify PID
PID=$(ssh "${DROPLET_HOST}" "pgrep -f yellow_library_harvester.py || echo 'not running'")

if [ "${PID}" = "not running" ]; then
    echo "[$(date)] ERROR: harvester did not start"
    exit 1
fi

echo "[$(date)] Harvester started on ${DROPLET_HOST}, PID=${PID}"
echo "Monitor with: ssh ${DROPLET_HOST} 'tail -f ${DROPLET_DIR}/logs/yellow_library_harvester.log'"
