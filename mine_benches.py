# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
# mine_benches.py — Run inside your YP repo root
import os, re, json, subprocess, sys
from pathlib import Path
from datetime import datetime

REPO_ROOT = Path(".").resolve()
OUTPUT_FILE = REPO_ROOT / "benchmark_extract.json"

SKIP_DIRS = {
    '.git', '.venv', '.venv_pdf', 'venv', '__pycache__', '.pytest_cache',
    '.aider.tags.cache.v4', '.hypothesis', '.phoenix_state', '.tmp',
    'data', 'data.snapshot.pre-auto', 'archive', 'encoder_backups',
    'ann_benchmarks', 'arxiv-public-datasets', 'cgt_v2', 'cgt_v4',
    'target', 'node_modules', 'dist', 'build',
}

TIME_PATTERNS = [
    (r'(\d+\.?\d*)\s*(μs|us|micros|microseconds)', 'time'),
    (r'(\d+\.?\d*)\s*(ms|millis|milliseconds)', 'time'),
    (r'(\d+\.?\d*)\s*(s|sec|seconds)', 'time'),
    (r'P50\s*[~=:]\s*(\d+\.?\d*)\s*(μs|us|ms|s)', 'percentile'),
    (r'P95\s*[~=:]\s*(\d+\.?\d*)\s*(μs|us|ms|s)', 'percentile'),
    (r'P99\s*[~=:]\s*(\d+\.?\d*)\s*(μs|us|ms|s)', 'percentile'),
    (r'(\d+\.?\d*)\s*x\s*faster', 'speedup'),
    (r'R@1\s*[~=:]\s*(\d+\.?\d*)%', 'recall'),
    (r'R@5\s*[~=:]\s*(\d+\.?\d*)%', 'recall'),
    (r'R@10\s*[~=:]\s*(\d+\.?\d*)%', 'recall'),
    (r'(\d+\.?\d*)\s*QPS', 'qps'),
    (r'build[:\s]+(\d+\.?\d*)\s*(μs|us|ms|s|min|minutes)', 'build'),
    (r'query[:\s]+(\d+\.?\d*)\s*(μs|us|ms|s)', 'query'),
    (r'latency[:\s]+(\d+\.?\d*)\s*(μs|us|ms|s)', 'latency'),
]

QUICK_FILTER = re.compile(
    r'\b(\d+\.?\d*\s*(μs|us|micros|ms|millis|s|sec|seconds|min|minutes)|'
    r'P50|P95|P99|R@1|R@5|R@10|QPS|FAISS|benchmark|latency|query|build|recall|speedup|x faster)\b',
    re.IGNORECASE
)

BENCH_GLOBS = [
    "*bench*.py", "*bench*.rs", "*bench*.sh", "*bench*.md",
    "*test*.py", "*test*.rs", "soak*.py", "soak*.rs",
    "*benchmark*", "*perf*", "*timing*",
    "results*.json", "results*.md", "results*.txt",
]

def scan_file(path):
    hits = []
    try:
        text = path.read_text(errors='ignore')
    except Exception:
        return hits
    
    if not QUICK_FILTER.search(text):
        return hits
    
    for pat, tag in TIME_PATTERNS:
        for m in re.finditer(pat, text, re.IGNORECASE):
            start = max(m.start() - 120, 0)
            end = min(m.end() + 120, len(text))
            context = text[start:end].replace('\n', ' ')
            hits.append({
                "file": str(path.relative_to(REPO_ROOT)),
                "match": m.group(0),
                "context": context.strip(),
                "line_no": text[:m.start()].count('\n') + 1,
                "tag": tag,
            })
    return hits

def should_skip_dir(path):
    for part in path.parts:
        if part in SKIP_DIRS:
            return True
    return False

def scan_git_log():
    try:
        log = subprocess.check_output(
            ["git", "log", "--all", "--oneline", "--grep=bench\\|perf\\|timing\\|QPS\\|R@1\\|FAISS"],
            text=True, cwd=REPO_ROOT, timeout=60
        )
    except Exception as e:
        return [{"error": str(e)}]
    
    commits = []
    for line in log.strip().split('\n'):
        if not line.strip():
            continue
        parts = line.split(' ', 1)
        if len(parts) == 2:
            commits.append({"hash": parts[0], "message": parts[1]})
    return commits

def scan_artifacts():
    artifacts = []
    for glob in BENCH_GLOBS:
        for path in REPO_ROOT.rglob(glob):
            if path.is_file() and path.stat().st_size < 5_000_000:
                if not should_skip_dir(path):
                    artifacts.append({
                        "path": str(path.relative_to(REPO_ROOT)),
                        "size_bytes": path.stat().st_size,
                        "modified": datetime.fromtimestamp(path.stat().st_mtime).isoformat(),
                    })
    return artifacts

def main():
    print(f"🔍 Scanning {REPO_ROOT} ...")
    
    all_hits = []
    scanned = 0
    for path in REPO_ROOT.rglob("*"):
        if not path.is_file():
            continue
        if should_skip_dir(path):
            continue
        if path.stat().st_size > 500_000:
            continue
        if path.suffix not in ('.py', '.rs', '.md', '.txt', '.json', '.sh', '.toml', '.yaml', '.yml'):
            continue
        scanned += 1
        hits = scan_file(path)
        all_hits.extend(hits)
    
    print(f"Scanned {scanned} files, found {len(all_hits)} pattern matches.")
    
    data = {
        "extracted_at": datetime.now().isoformat(),
        "repo": str(REPO_ROOT),
        "source_matches": all_hits,
        "git_commits": scan_git_log(),
        "artifact_files": scan_artifacts(),
    }
    
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(data, f, indent=2)
    
    print(f"💾 Saved to {OUTPUT_FILE}")
    print(f"   Source matches: {len(all_hits)}")
    print(f"   Bench commits:  {len(data['git_commits'])}")
    print(f"   Artifacts:      {len(data['artifact_files'])}")
    
    print("\n📊 Quick Snippets:")
    seen = set()
    for h in all_hits[:50]:
        key = (h['file'], h['line_no'], h['match'].lower().strip())
        if key not in seen:
            seen.add(key)
            print(f"   [{h['file']}:{h['line_no']}] ({h['tag']}) {h['match']}")
            print(f"      → {h['context'][:120]}...")

if __name__ == "__main__":
    main()
