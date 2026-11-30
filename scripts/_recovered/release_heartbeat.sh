#!/bin/bash
# release_heartbeat.sh — weekly JOSS-clock heartbeat (called after the governor exam).
# Copies the governor's health ledger into the public release repo as a dated
# result file + CHANGELOG entry, commits and pushes. Silent no-op if nothing new.
set -euo pipefail
SRC=/Users/mac/yellow_phoenix
REL=/Users/mac/yellow_phoenix_release
HEALTH="$SRC/data/vines/health.jsonl"
[ -f "$HEALTH" ] || exit 0
STAMP=$(date +%F)
mkdir -p "$REL/results/governor"
cp "$HEALTH" "$REL/results/governor/health_$STAMP.jsonl"
cd "$REL"
export CR_TITLE="Governor weekly health exam ($STAMP)"
python3 - <<'EOF'
import os, pathlib
title = os.environ["CR_TITLE"]
p = pathlib.Path("CHANGELOG.md")
t = p.read_text()
entry = f"- {title} — vine self-exam ledger snapshot (`results/governor/`).\n"
head, sep, rest = t.partition("### Added\n")
if sep:
    t = head + sep + entry + rest
else:
    t = t.replace("## [Unreleased]\n", "## [Unreleased]\n\n### Added\n" + entry + "\n", 1)
p.write_text(t)
EOF
if git diff --quiet && git diff --cached --quiet; then
  echo "heartbeat: nothing new"
  exit 0
fi
git add -A
git commit -m "$CR_TITLE"
git push
echo "heartbeat committed: $CR_TITLE"
