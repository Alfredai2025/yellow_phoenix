# Yellow Phoenix — Port Module 10: run_aider_sandboxed.sh

Read this file:
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/scripts/run_aider_sandboxed.sh

Create a clean rewrite at:
~/yellow_phoenix/scripts/run_aider_sandboxed.sh

## RULES
- Update ALL paths to point to ~/yellow_phoenix
- Remove hardcoded user names (mac, etc.) — use $HOME or ~/
- Remove hardcoded home directories (/Users/mac/) — use $HOME
- Add comments explaining what each section does
- Use set -euo pipefail for safety
- Add a --dry-run flag

## CORE LOGIC
- Run Aider inside a sandboxed environment
- Set up PYTHONPATH to include ~/yellow_phoenix/python
- Activate the virtual environment at ~/yellow_phoenix/.venv
- Set any required environment variables (HF_ENDPOINT, API keys, etc.)
- Constrain Aider to only modify files within ~/yellow_phoenix
- Log all Aider output to ~/yellow_phoenix/logs/aider_$(date).log
- Handle SIGTERM gracefully — save Aider state before exiting

## EXPECTED STRUCTURE

#!/bin/bash
set -euo pipefail

YELLOW_PHOENIX_HOME="${YELLOW_PHOENIX_HOME:-$HOME/yellow_phoenix}"
VENV_PATH="$YELLOW_PHOENIX_HOME/.venv"
AIDER_LOG_DIR="$YELLOW_PHOENIX_HOME/logs"
DRY_RUN=false

# Functions:
# show_help() — usage information
# validate_environment() — check .venv exists, check aider is installed
# setup_sandbox() — set PYTHONPATH, activate venv, set env vars
# run_aider() — execute aider with constrained arguments
# log_output() — tee output to log file
# cleanup() — handle SIGTERM, save state

## COMMIT
Message: "feat(deploy): port run_aider_sandboxed.sh from legacy Phoenix"
