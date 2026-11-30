#!/usr/bin/env python3
"""brain_dryrun.py — prove the API brain on ONE banked proposal, spend capped.

Usage: python3 scripts/brain_dryrun.py [proposal_id]
Default: lowest-risk pending proposal in the drawer.

Reads the drawer READ-ONLY. Writes data/brain_designed/<id>.py + <id>.json.
The drawer, the sandbox, and the promotion pipeline are NOT touched — output is
for Marc's eyeballs first (hand-off brief step 2). P27: loud failures, retries
live in llm_consult.
"""
import difflib
import json
import os
import py_compile
import sqlite3
import sys
import tempfile

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)
from yp_autonomic.llm_consult import consult  # noqa: E402

DB = os.path.join(BASE, "data", "mutation_proposals.db")
OUTDIR = os.path.join(BASE, "data", "brain_designed")
TOKEN_LOG = os.path.join(BASE, "logs", "llm_consult_tokens.jsonl")


def main():
    pid = sys.argv[1] if len(sys.argv) > 1 else None
    con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    if pid:
        row = con.execute(
            "SELECT id, target, mutation_type, description, rationale, risk_score "
            "FROM proposals WHERE id=?", (pid,)).fetchone()
    else:
        row = con.execute(
            "SELECT id, target, mutation_type, description, rationale, risk_score "
            "FROM proposals WHERE status='pending' ORDER BY risk_score ASC LIMIT 1").fetchone()
    con.close()
    if not row:
        print(f"LOUD FAIL: proposal {pid!r} not found"); sys.exit(1)
    pid, target, mtype, desc, rationale, risk = row
    src_path = os.path.join(BASE, target)
    if not os.path.exists(src_path):
        print(f"LOUD FAIL: target file missing: {target}"); sys.exit(1)
    src = open(src_path).read()

    payload = (
        f"MUTATION PROPOSAL {pid}\n"
        f"target file: {target}\nmutation_type: {mtype}\nrisk_score: {risk}\n"
        f"description: {desc}\nrationale: {rationale}\n\n"
        f"CURRENT CONTENT of {target}:\n{src}\n\n"
        "Output the complete new content of the file with the smallest safe change "
        "that realizes this proposal."
    )
    tokens_before = sum(json.loads(l)["total_tokens"] for l in open(TOKEN_LOG)) if os.path.exists(TOKEN_LOG) else 0
    print(f"designing for {pid} (target {target}, {len(src)} bytes)...", flush=True)
    out = consult("mutation_design", payload)
    tokens_after = sum(json.loads(l)["total_tokens"] for l in open(TOKEN_LOG))

    os.makedirs(OUTDIR, exist_ok=True)
    meta = {"proposal_id": pid, "target": target, "tokens_this_call": tokens_after - tokens_before}
    if out.strip().startswith("CANNOT_REALIZE"):
        meta["result"] = out.strip()
        json.dump(meta, open(os.path.join(OUTDIR, pid + ".json"), "w"), indent=1)
        print("brain declined honestly:", out.strip()); return

    text = out.strip()
    if text.startswith("```"):  # models occasionally fence despite instructions
        text = text.split("\n", 1)[1].rsplit("```", 1)[0]
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
        tf.write(text); tmp = tf.name
    try:
        py_compile.compile(tmp, doraise=True)
        meta["compile_ok"] = True
    except py_compile.PyCompileError as e:
        meta["compile_ok"] = False
        meta["compile_error"] = str(e)[:300]
    finally:
        os.unlink(tmp)

    diff = list(difflib.unified_diff(src.splitlines(), text.splitlines(), lineterm=""))
    adds = sum(1 for l in diff if l.startswith("+") and not l.startswith("+++"))
    dels = sum(1 for l in diff if l.startswith("-") and not l.startswith("---"))
    meta.update({"diff_added": adds, "diff_removed": dels, "new_bytes": len(text)})
    open(os.path.join(OUTDIR, pid + ".py"), "w").write(text)
    json.dump(meta, open(os.path.join(OUTDIR, pid + ".json"), "w"), indent=1)
    print(json.dumps(meta, indent=1))
    print(f"artifacts: data/brain_designed/{pid}.py / .json — AWAITING MARC'S EYEBALLS (no pipeline writes)")


if __name__ == "__main__":
    main()
