# Yellow Phoenix — Port Module 9: install_launchd.sh

Read this file:
~/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/scripts/install_launchd.sh

Create a clean rewrite at:
~/yellow_phoenix/scripts/install_launchd.sh

## RULES
- Update ALL paths to point to ~/yellow_phoenix
- Remove hardcoded user names (mac, etc.) — use $HOME or ~/
- Remove hardcoded home directories (/Users/mac/) — use $HOME
- Add comments explaining what each section does
- Make it idempotent (safe to run multiple times)
- Use set -euo pipefail for safety
- Add a --dry-run flag that shows what it would do without doing it

## CORE LOGIC
- Install a macOS LaunchAgent plist that auto-starts Yellow Phoenix on boot
- The plist should run the orchestrator main loop
- Should handle both user LaunchAgents (~/Library/LaunchAgents/) and system LaunchDaemons (requires sudo)
- Should load the plist with launchctl
- Should verify the installation worked

## EXPECTED STRUCTURE

#!/bin/bash
set -euo pipefail

YELLOW_PHOENIX_HOME="${YELLOW_PHOENIX_HOME:-$HOME/yellow_phoenix}"
PLIST_NAME="com.yellowphoenix.orchestrator.plist"
DRY_RUN=false

# Functions:
# show_help() — usage information
# validate_environment() — check macOS version, check launchctl exists
# generate_plist() — create the plist XML pointing to $YELLOW_PHOENIX_HOME
# install_plist() — copy to ~/Library/LaunchAgents/ and load
# verify_installation() — check launchctl list shows the service
# uninstall() — remove plist and unload

## COMMIT
Message: "feat(deploy): port install_launchd.sh from legacy Phoenix"
