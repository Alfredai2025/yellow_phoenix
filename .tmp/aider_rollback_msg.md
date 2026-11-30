Port the rollback engine from the reference tree to the canonical Yellow Phoenix tree.

Read the source file at:
/Users/mac/Desktop/Phoenix All Folders/03_Yellow_Phoenix_46GB_Reference/core/rollback_engine.py

Create two new files in the canonical tree `~/yellow_phoenix`:
1. `python/core/rollback_engine.py`
2. `tests/test_rollback_engine.py`

Rules for the rewrite:
- No imports from any old Phoenix tree (no `phoenix_`, `red_phoenix`, `alfred_`, etc.)
- No biological metaphors (no "cell", "organism", "immune", "healing", "awakening", etc.)
- Use geometric/physical/software language (snapshot, safe point, rollback, restore, manifest, hash, quarantine)
- Keep the core logic: create safe point, restore from safe point, hash verification, quarantine current state before restore, prune old safe points, disk-space check
- Replace external dependencies with simple local implementations:
  - Replace `ForensicsLogger` with plain append-only JSONL logging to `lessons_learned.jsonl`.
  - Replace `PowerMode` enum with a simple local enum/class (`HIGH`, `LOW`, `PAUSED`).
  - Replace telemetry callback types with plain `Callable` or `None`.
- Make `project_root`, `autopoiesis_dir`, `knowledge_dir`, and `snapshots_dir` configurable via constructor; use sensible defaults relative to the module file or temp dirs for tests.
- Keep the `SafePoint` dataclass.
- Add a small test file that:
  - Creates a temporary workspace directory,
  - Creates a rollback engine pointing at it,
  - Creates a safe point,
  - Modifies the workspace state,
  - Restores the safe point,
  - Asserts the original state is back.

Do not modify any other files. Output only the diffs for the two new files. Commit when done.
