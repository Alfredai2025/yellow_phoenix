#!/usr/bin/env python3
"""
CGT Repository Watcher
Monitors source/docs files for changes and feeds structural analysis to the CGT digest.
Respects AGENTS.md: uses only approved operator 033; no Hamming-only scorers; no proxy operators.

Usage:
    python cgt_watcher.py           # single scan + digest
    python cgt_watcher.py --loop    # poll every 60s
"""

import json
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STATE_FILE = ROOT / ".cgt_watcher_state.json"
DIGEST_FILE = ROOT / "logs" / "cgt" / "digest.md"
WATCHED_PATHS = [
    ROOT / "src",
    ROOT / "docs",
    ROOT / "PROOF_OF_LIFE.md",
]


def collect_files() -> dict:
    """Collect all watched files with current mtime and size."""
    files = {}
    for entry in WATCHED_PATHS:
        if entry.is_file():
            stat = entry.stat()
            files[str(entry)] = {"mtime": stat.st_mtime, "size": stat.st_size}
        elif entry.is_dir():
            pattern = "*.rs" if entry.name == "src" else "*.md"
            for f in entry.rglob(pattern):
                if f.is_file():
                    stat = f.stat()
                    files[str(f)] = {"mtime": stat.st_mtime, "size": stat.st_size}
    return files


def load_state() -> dict:
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {}


def save_state(state: dict):
    STATE_FILE.write_text(json.dumps(state, indent=2))


def extract_invariants(text: str) -> dict:
    """Lightweight invariant extraction for Rust source files."""
    return {
        "sequential_ids": "cell_id as usize" in text and "idx < self.data.len()" in text,
        "fixed_hash_len": "FLAT_HASH_LEN: usize = 32" in text,
        "checksum_verified": "verify_checksum" in text,
        "atomic_persist": "sync_all" in text and "rename" in text,
        "memory_quota": "can_fit" in text,
        "no_hashmap": "HashMap" not in text,
        "o1_query": "pub fn query(&self" in text and "data[cell_id" in text,
    }


def run_analyzer():
    """Invoke cgt_analyze.py if it exists."""
    analyzer = ROOT / "cgt_analyze.py"
    if not analyzer.exists():
        return None
    try:
        result = subprocess.run(
            [sys.executable, str(analyzer)],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=60,
        )
        return result.stdout + (f"\nERROR: {result.stderr}" if result.stderr else "")
    except Exception as e:
        return f"Analyzer failed: {e}"


def write_digest(changes: list, analyzer_output: str):
    DIGEST_FILE.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().isoformat()
    lines = [
        f"## CGT Watcher Digest — {timestamp}",
        "",
        "**Operator:** 033 (8×64 counting)",
        "**Approved:** yes",
        "**Rejected operators:** 014 (Hamming-only), 030 (proxy)",
        "",
        "### Changed / new files",
    ]
    for path, event in changes:
        lines.append(f"- `{event}`: `{path}`")
    lines.append("")

    # Include invariant summary for Rust files
    rust_changes = [p for p, _ in changes if p.endswith(".rs")]
    if rust_changes:
        lines.append("### Invariant scan")
        for path in rust_changes:
            text = Path(path).read_text()
            inv = extract_invariants(text)
            ok = sum(inv.values())
            lines.append(f"- `{Path(path).name}`: {ok}/{len(inv)} invariants held")
        lines.append("")

    if analyzer_output:
        lines.append("### Analyzer output")
        lines.append("```text")
        lines.append(analyzer_output.strip())
        lines.append("```")
        lines.append("")

    lines.append("---")
    lines.append("")

    with open(DIGEST_FILE, "a") as f:
        f.write("\n".join(lines) + "\n")

    print(f"[CGT Watcher] Digest appended to {DIGEST_FILE}")


def scan_once() -> bool:
    previous = load_state()
    current = collect_files()

    changes = []
    for path, info in current.items():
        prev = previous.get(path)
        if prev is None:
            changes.append((path, "new"))
        elif prev != info:
            changes.append((path, "modified"))

    if not changes:
        print("[CGT Watcher] No changes detected.")
        return False

    print(f"[CGT Watcher] Detected {len(changes)} change(s):")
    for path, event in changes:
        print(f"  {event}: {path}")

    analyzer_output = run_analyzer()
    write_digest(changes, analyzer_output or "")
    save_state(current)
    return True


def main():
    loop_mode = "--loop" in sys.argv
    interval_s = 60

    print("[CGT Watcher] Starting CGT repository watcher...")
    print(f"[CGT Watcher] Watching: {[str(p) for p in WATCHED_PATHS]}")

    while True:
        scan_once()
        if not loop_mode:
            break
        print(f"[CGT Watcher] Sleeping {interval_s}s...")
        time.sleep(interval_s)


if __name__ == "__main__":
    main()
