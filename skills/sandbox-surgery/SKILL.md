---
name: sandbox-surgery
description: Safely modify the Yellow autopoiesis organism — the full immune-system procedure (plan, permission, diff, SelfModificationSandbox vetting, git commit, restart, record). Use whenever any change to /root/yellow_phoenix organism code is proposed.
---

# Sandbox Surgery — how Yellow changes itself safely

The organism's own immune system vets every change. Proven 2026-11-30 (mutation-001).

## Procedure (every step mandatory)
1. **Plan + permission**: written plan to the user; explicit per-item approval. No approval, no surgery.
2. **Scan first**: prove the change doesn't duplicate existing machinery (synonym fan-out, all file types, Phase markers, Rust feature gates).
3. **Build the diff** against the CURRENT server file (never from memory): exact-match anchors, assert count==1. Compile-check locally (py_compile).
4. **Submit to the immune system** — the sandbox copies the tree, syntax-gates every .py, import-tests `yp_autonomic.agent`, runs ChangeValidation, cuts a git tag, promotes only on full pass:

```python
import sys; sys.path.insert(0, "/root/yellow_phoenix")
from yp_autonomic.sandbox import SelfModificationSandbox
sb = SelfModificationSandbox(timeout_sec=120, project_root="/root/yellow_phoenix")
r = sb.propose("<change-id>", "<description>", {"<relpath>": open("<newfile>").read()})
# r == {"success": True, "stage": "promoted"} or a refusal with stage+error
```

5. **A refusal is INFORMATION** — read the stage: `syntax` (tree-wide gate; may expose pre-existing breakage — see join_citations_s2 lesson), `import`, `validation`. Fix the cause, never bypass the gate.
6. **Commit** on the server repo: one commit per change, message names the sandbox tag.
7. **Restart + verify**: `systemctl restart yp-autopoiesis`; watch the log for the changed behavior; confirm the intended effect with a measurement (e.g. drawer count froze).
8. **Record**: row in CONNECTION_MAP (living doc) + regen PDF + sync; ledger line if it's a measurement.

## Known blockers (history)
- Tree-wide syntax gate: ONE broken legacy .py blocks ALL promotions (fixed: join_citations_s2.py stray paren, commit bd18816).
- Sandbox needs git in project_root (present since baseline 083ef4f) and runs as root (safe.directory configured).
- `_copy_project` copies only yp_autonomic/, src/, scripts/ + top-level .py — data/target never copied (safe, fast).
