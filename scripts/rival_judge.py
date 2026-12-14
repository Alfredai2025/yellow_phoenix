#!/usr/bin/env python3
"""rival_judge.py — Upgrade 2 (2026-12-14): independent DeepSeek-V4-Pro Judge pass.

Reviews the top ~15 NEW-CANDIDATE rival mechanism cards against Yellow's public
engine design + banked/killed lever names, and writes a sharp Top-5 shortlist.
Cost-capped: 1 LLM call, <=14k chars in, <=3k tokens out (< $0.02).
Never edits engine code or uploads anything.
"""
import glob
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))
from yp_autonomic import llm_consult as lc  # noqa: E402

STUDY_DIR = ROOT / "data" / "rival_study"
CARDS_DIR = STUDY_DIR / "cards"
VERDICTS_FILE = STUDY_DIR / "judged_verdicts.json"
SHORTLIST_FILE = STUDY_DIR / "JUDGED_SHORTLIST.md"
REPORT_FILE = STUDY_DIR / "GOAL26_REPORT.md"
MAX_CARDS = 15

YELLOW_DESIGN = (
    "YellowPhoenixOne: single-threaded Rust Vamana graph walk (R=32/64, L=400, alpha=1.05, "
    "passes=2, h2+ssg prune) over 2-bit ITQ-rotated codes (50B @ d=200, 96B @ d=384) with "
    "exact f32 re-rank of the ef pool (RERANK=1). Serve paths: d=200 fast path (Kernel2 LUT, "
    "greedy2c coloc + Heap4 + row64) and generic-d path (DynKernel AVX-512 FMA / AVX2 batch-8, "
    "greedy_dyn + greedy_dyn_coloc + Heap4Min/Heap4Max). CLOC v1 coloc2bit.bin works for all d%4==0. "
    "mmap f32 payload; visited bitset; NO metadata filter; NO live insert/delete in pq_vamana."
)
BANKED_KILLED = (
    "BANKED: h2+ssg/angular/occlusion prune; per-edge/per-node colocation & fused rows (coloc, sc2rows, row64); "
    "4-ary heaps (heap4); MADV_HUGEPAGE + pre-fault; auto-tuned prefetch (po=32); ITQ / Hadamard rotation; "
    "two-pass build + refine; visited bitset / epoch marks. "
    "KILLED/PARITY: LinearPool/MrPool sorted-array pool; admission graph-row prefetch; multi-rotation sign voting; "
    "1-bit codes (false ceiling); 4-bit codes (tie); bound-certified screening; rivals' queue discipline (±2%)."
)


def load_candidates():
    cards = []
    for p in sorted(CARDS_DIR.glob("*.json")):
        c = json.loads(p.read_text())
        ref = str(c.get("source_ref", "")).lower()
        if c.get("verdict") != "NEW-CANDIDATE" or "/python/" in ref or "bindings." in ref:
            continue
        cards.append(c)
    # Diverse shortlist: round-robin across rivals, low/medium risk first
    rank_risk = {"low": 0, "medium": 1, "high": 2}
    cards.sort(key=lambda c: rank_risk.get(str(c.get("risk", "high")).lower(), 3))
    by_rival, picked, seen_names = {}, [], set()
    for c in cards:
        norm = re.sub(r"[^a-z0-9]", "", str(c.get("name", "")).lower())
        if norm in seen_names:
            continue
        seen_names.add(norm)
        by_rival.setdefault(c.get("rival", "?"), []).append(c)
    while len(picked) < MAX_CARDS and any(by_rival.values()):
        for r in sorted(by_rival):
            if by_rival[r] and len(picked) < MAX_CARDS:
                picked.append(by_rival[r].pop(0))
    return picked


def parse_json_array(raw):
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S).strip()
    a, b = s.find("["), s.rfind("]")
    if a < 0 or b <= a:
        return []
    try:
        return [x for x in json.loads(s[a:b + 1]) if isinstance(x, dict)]
    except Exception:
        return []


def run_judge():
    cands = load_candidates()
    if not cands:
        print("judge: no NEW-CANDIDATE cards yet")
        return None
    slim = [{
        "name": c.get("name"), "rival": c.get("rival"), "source_ref": c.get("source_ref"),
        "target_rust_file": c.get("target_rust_file"), "risk": c.get("risk"),
        "mechanism": str(c.get("mechanism", ""))[:600],
        "invariants": str(c.get("invariants", ""))[:300],
        "expected_effect": c.get("expected_effect"),
    } for c in cands]
    payload = (
        f"YELLOW ENGINE DESIGN:\n{YELLOW_DESIGN}\n\n"
        f"GRAVEYARD / BANKED LEVERS:\n{BANKED_KILLED}\n\n"
        f"CANDIDATE CARDS ({len(slim)}):\n" + json.dumps(slim, ensure_ascii=False)
    )[:14_000]
    raw = lc.consult("mechanism_judge", payload)
    verdicts = parse_json_array(raw)
    VERDICTS_FILE.write_text(json.dumps(verdicts, indent=1, ensure_ascii=False))

    top5 = sorted([v for v in verdicts if v.get("judge_verdict") == "TOP5"],
                  key=lambda v: int(v.get("priority") or 9))[:5]
    lines = [
        "# Goal #26 — Independent Judge Shortlist (DeepSeek-V4-Pro)",
        f"*Generated {time.strftime('%Y-%m-%d %H:%M:%S')} · {len(cands)} candidates reviewed · "
        f"{len(top5)} TOP5 picks · {sum(1 for v in verdicts if v.get('judge_verdict') == 'DUPLICATE')} duplicates filtered*",
        "",
        "| Priority | Mechanism | Rival | Target Rust file | Judge reason |",
        "|---:|---|---|---|---|",
    ]
    by_name = {c.get("name"): c for c in cands}
    for v in top5:
        c = by_name.get(v.get("name"), {})
        lines.append(f"| {v.get('priority')} | **{v.get('name')}** | {c.get('rival', '?')} | `{c.get('target_rust_file', '?')}` | {v.get('reason', '')} |")
    lines += ["", "## All Judge verdicts", "| Mechanism | Verdict | Reason |", "|---|---|---|"]
    for v in verdicts:
        lines.append(f"| {v.get('name')} | `{v.get('judge_verdict')}` | {v.get('reason', '')} |")
    SHORTLIST_FILE.write_text("\n".join(lines) + "\n")

    # Prepend Top-5 into GOAL26_REPORT.md (replace any prior judge block)
    if REPORT_FILE.exists():
        rep = REPORT_FILE.read_text()
        rep = re.sub(r"## 🏆 Independent Judge Top-5.*?(?=\n## |\Z)", "", rep, flags=re.S)
        block = "## 🏆 Independent Judge Top-5 (see JUDGED_SHORTLIST.md)\n" + "\n".join(lines[4:4 + 3 + len(top5)]) + "\n\n"
        rep = rep.replace("\n## 1. Ranked NEW-CANDIDATE upgrades", "\n" + block + "\n## 1. Ranked NEW-CANDIDATE upgrades", 1)
        REPORT_FILE.write_text(rep)
    print(f"judge: {len(verdicts)} verdicts, {len(top5)} TOP5 → {SHORTLIST_FILE}")
    return verdicts


if __name__ == "__main__":
    run_judge()
