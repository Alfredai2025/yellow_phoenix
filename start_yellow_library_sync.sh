#!/bin/bash
cd /Users/mac/yellow_phoenix
/Users/mac/yellow_phoenix/.venv/bin/python3 yellow_library_sync_daemon.py > /Users/mac/yellow_library/logs/daemon.out 2>&1 &
echo $! > /Users/mac/yellow_library/logs/daemon.pid
echo "Yellow Library sync daemon started (PID $!)"
