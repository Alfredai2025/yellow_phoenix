#!/usr/bin/env python3
"""cheatsheet_consolidate.py — Sleep-time memory consolidation for the Living Cheatsheet.

Approved 2026-12-18. Runs ONLY in a quiet window (or --force for tests/maintenance):
  1. Ebbinghaus sleep decay on unrecalled candidate strength; prune stale (>7d) unverified candidates.
  2. Deduplicate identical verified responses across prompt keys (keep highest-ranked entry).
  3. Distill campaign ledger + token-log tail into top hot prefixes, failure lessons & spec table
     (Generative Agents reflection) -> data/CHEATSHEET_REFLECTIONS.md + .json.
  4. Export verified responses + accepted fix spans -> data/cheatsheet_static_corpus.txt
     (ready for `llama-lookup-create` -> `-lcs` warm start on tomorrow's first read).
  5. Append structured audit event to data/reading_room/audit.log. Never deletes raw logs.

Usage:
  python3 scripts/cheatsheet_consolidate.py [--force] [--json]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))

from yp_autonomic.living_cheatsheet import get_cheatsheet, sha256_text  # noqa: E402

CAMP_LEDGER = ROOT / "data" / "research_campaign" / "ledger.jsonl"
TOKEN_LOG = ROOT / "logs" / "llm_consult_tokens.jsonl"
OUT_MD = ROOT / "data" / "CHEATSHEET_REFLECTIONS.md"
OUT_JSON = ROOT / "data" / "cheatsheet_reflections.json"
OUT_CORPUS = ROOT / "data" / "cheatsheet_static_corpus.txt"
AUDIT_LOG = ROOT / "data" / "reading_room" / "audit.log"
STALE_CANDIDATE_DAYS = 7.0


def _tail_jsonl(path: Path, max_lines: int = 20000) -> list:
    if not path.exists():
        return []
    try:
        from collections import deque
        out = []
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in deque(f, maxlen=max_lines):
                try:
                    out.append(json.loads(line))
                except Exception:
                    continue
        return out
    except Exception:
        return []


def quiet_window_ok() -> bool:
    if (ROOT / "MASTER_OFF").exists():
        return False
    try:
        load1 = float(open("/proc/loadavg").read().split()[0])
    except Exception:
        load1 = 0.0
    return load1 <= 2.0


def consolidate(force: bool = False) -> dict:
    if not force and not quiet_window_ok():
        return {"status": "skipped_not_quiet"}
    cs = get_cheatsheet()
    now = cs.clock()
    pruned = 0
    decayed = 0

    # 1. Ebbinghaus decay + stale candidate pruning (verified memories are never age-pruned).
    for key, e in list(cs.answers.entries.items()):
        age_h = max(0.0, (now - float(e.get("last_read", now))) / 3600.0)
        if e.get("tier") == "verified":
            continue
        e["strength"] = max(0.5, float(e.get("strength", 4.0)) * math.exp(-age_h / 72.0))
        decayed += 1
        if age_h > STALE_CANDIDATE_DAYS * 24.0 and int(e.get("verified_passes", 0)) == 0:
            cs.answers.remove(key)
            pruned += 1

    # 2. Deduplicate identical responses (keep highest-ranked key, merge verified_passes).
    by_resp = defaultdict(list)
    for k, e in cs.answers.entries.items():
        v = e.get("value") or {}
        resp = v.get("response") if isinstance(v, dict) else None
        if resp:
            by_resp[sha256_text(resp)].append(k)
    merged = 0
    for _, keys in by_resp.items():
        if len(keys) < 2:
            continue
        keys.sort(key=lambda k: cs.answers.rank_score(k, now), reverse=True)
        keep = keys[0]
        tot_passes = sum(int(cs.answers.entries[k].get("verified_passes", 0)) for k in keys)
        cs.answers.entries[keep]["verified_passes"] = tot_passes
        for dup in keys[1:]:
            cs.answers.remove(dup)
            merged += 1

    # 3. Reflection over campaign ledger + token log.
    ledger = _tail_jsonl(CAMP_LEDGER, 10000)
    verdict_counts = Counter(str(r.get("campaign_verdict") or r.get("verdict") or "?") for r in ledger)
    stage_counts = Counter(str(r.get("stage") or "?") for r in ledger if r.get("campaign_verdict") != "WIN")
    tokens = _tail_jsonl(TOKEN_LOG, 20000)
    cls_lat = defaultdict(list)
    trunc = 0
    for r in tokens:
        c = str(r.get("class") or "?")
        if r.get("latency_s"):
            cls_lat[c].append(float(r["latency_s"]))
        if r.get("finish_reason") == "length" or r.get("truncated"):
            trunc += 1

    hot_prefixes = sorted(
        ((k, cs.prefixes.retention(k, now), e["value"].get("chars", 0))
         for k, e in cs.prefixes.entries.items()),
        key=lambda x: cs.prefixes.rank_score(x[0], now), reverse=True,
    )[:10]
    lessons = [
        "- `pre_bench_reviewer_rejected`: require complete REPLACE_FN/APPEND_CODE + non-vacuous custom #[test].",
        "- `compile_failed`: check exact struct fields & sibling callers before emitting REPLACE_FN.",
        "- `truncated_json`: shrink target files to 1 and request compact JSON (<350 tokens).",
    ]
    summary = {
        "status": "consolidated",
        "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(now)),
        "pruned_stale_candidates": pruned,
        "decayed_candidates": decayed,
        "merged_duplicate_responses": merged,
        "verified_answers": sum(1 for e in cs.answers.entries.values() if e.get("tier") == "verified"),
        "campaign_verdicts": dict(verdict_counts),
        "top_failure_stages": dict(stage_counts.most_common(8)),
        "truncated_responses_in_window": trunc,
        "mean_latency_s_by_class": {c: round(sum(v) / len(v), 2) for c, v in cls_lat.items() if v},
        "spec_ema": cs.spec_ema,
        "hot_prefixes": [{"key": k, "retention": round(r, 4), "chars": ch} for k, r, ch in hot_prefixes],
        "cheatsheet_stats": cs.stats(),
    }

    # 4. Export warm static n-gram corpus (verified text only).
    OUT_CORPUS.parent.mkdir(parents=True, exist_ok=True)
    corpus_parts = []
    seen_resp = set()
    for k, e in cs.answers.entries.items():
        if e.get("tier") != "verified":
            continue
        resp = (e.get("value") or {}).get("response", "")
        h = sha256_text(resp)
        if resp and h not in seen_resp:
            seen_resp.add(h)
            corpus_parts.append(resp)
    for e in cs.spans.entries.values():
        if e.get("tier") == "verified":
            snip = (e.get("value") or {}).get("snippet", "")
            if snip:
                corpus_parts.append(snip)
    corpus_text = "\n\n".join(corpus_parts)
    tmp_c = OUT_CORPUS.with_suffix(".txt.tmp")
    tmp_c.write_text(corpus_text, encoding="utf-8")
    os.replace(tmp_c, OUT_CORPUS)
    summary["static_corpus_bytes"] = len(corpus_text.encode("utf-8"))

    # 5. Persist reflections + compacted cheatsheet + audit event.
    OUT_JSON.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    md = [
        "# Living Cheatsheet — Sleep Consolidation Reflections",
        f"Generated: {summary['utc']}",
        "",
        f"- Verified answer shortcuts: **{summary['verified_answers']}** | pruned stale candidates: {pruned} | merged duplicates: {merged}",
        f"- Static warm n-gram corpus: **{summary['static_corpus_bytes']:,} bytes** (`data/cheatsheet_static_corpus.txt`)",
        f"- Campaign verdicts (window): `{summary['campaign_verdicts']}`",
        f"- Top failure stages: `{summary['top_failure_stages']}`",
        f"- Truncated responses in window: {trunc}",
        f"- Mean latency (s) by class: `{summary['mean_latency_s_by_class']}`",
        "",
        "## Speculation Controller (EMA)",
        "```json", json.dumps(cs.spec_ema, indent=2), "```",
        "",
        "## Durable Lessons",
        *lessons,
    ]
    OUT_MD.write_text("\n".join(md) + "\n", encoding="utf-8")
    cs._save()
    try:
        AUDIT_LOG.parent.mkdir(parents=True, exist_ok=True)
        with AUDIT_LOG.open("a", encoding="utf-8") as af:
            af.write(json.dumps({
                "ts": summary["utc"], "source": "cheatsheet_consolidate",
                "event": "SLEEP_CONSOLIDATION", "severity": "INFO",
                "message": f"pruned={pruned} merged={merged} verified={summary['verified_answers']} corpus_b={summary['static_corpus_bytes']}",
            }) + "\n")
    except Exception:
        pass
    return summary


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()
    res = consolidate(force=args.force)
    if args.json:
        print(json.dumps(res))
    else:
        print(f"[cheatsheet_consolidate] {res['status']} pruned={res.get('pruned_stale_candidates', 0)} "
              f"merged={res.get('merged_duplicate_responses', 0)} verified={res.get('verified_answers', 0)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
