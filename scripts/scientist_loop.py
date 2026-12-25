#!/usr/bin/env python3
"""scientist_loop.py — Hypothesis -> Experiment Plan -> Custom Test -> Reviewer #2 -> Lab Notebook.

Turns the rival campaign from a blind patch-tester into a scientist:
  1. design_experiment(card): V4-Pro reads the card + recent LAB_NOTEBOOK lessons and emits a
     falsifiable Experiment Plan (lane, target files, primary_ef, invariants, custom #[test]).
  2. review_experiment(...): independent V4-Pro "Reviewer #2" audits the diff + custom test +
     measured numbers for overfitting, weakened tie-breaking, or recall regressions.
  3. append_lab_notebook(...): writes Hypothesis / Method / Measured Result / Review / Lesson /
     Next Mutation to data/research_campaign/LAB_NOTEBOOK.md — fed back into future plans.
"""
import json
import os
import re
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
import sys
sys.path.insert(0, str(ROOT))

from yp_autonomic import llm_consult as lc  # noqa: E402
from yp_autonomic.evolution.rust_testbed import is_allowed_target  # noqa: E402
from scripts import scientist_organs as organs  # noqa: E402
from scripts import pre_llm_precedent as precedent  # noqa: E402

NOTEBOOK = ROOT / "data" / "research_campaign" / "LAB_NOTEBOOK.md"


def load_notebook_lessons(k: int = 6) -> str:
    if not NOTEBOOK.exists():
        return "(no prior experiments yet)"
    text = NOTEBOOK.read_text(errors="replace")
    blocks = [b.strip() for b in text.split("\n## ") if b.strip()]
    out = []
    for b in blocks[-k:]:
        lines = [ln for ln in b.splitlines()
                 if any(ln.startswith(p) for p in ("- **Lever:**", "- **Hypothesis:**", "- **Measured:**", "- **Lesson:**", "- **Next mutation:**"))]
        if lines:
            out.append("\n".join(lines))
    return "\n\n".join(out) if out else "(no prior lessons)"


def _parse_json(raw: str) -> dict:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip(), flags=re.I | re.S).strip()
    i, j = s.find("{"), s.rfind("}")
    if i >= 0 and j > i:
        s = s[i:j + 1]
    try:
        return json.loads(s)
    except json.JSONDecodeError as e:
        raise ValueError(f"truncated_or_invalid_json: {e}") from e


def design_experiment(card: dict, rag_hint: str = "") -> dict:
    """Step A: 0-token graveyard pre-screen -> GEOMATH laws + full vector RAG + IDF/CGT recall -> Plan."""
    if not card.get("_is_pair"):
        skip, why = organs.graveyard_prescreen(card)
        if skip:
            return {"_skip": True, "reason": why}
    brief = {
        "name": card.get("name"), "rival": card.get("rival"),
        "source_ref": card.get("source_ref"),
        "mechanism": str(card.get("mechanism", ""))[:800],
        "invariants": str(card.get("invariants", ""))[:400],
        "impl_sketch": str(card.get("impl_sketch", ""))[:500],
        "suggested_target": card.get("target_rust_file"),
        "prior_attempt": card.get("_parent_hint", ""),
    }
    # 0-token pre-LLM gate (2026-12-14, user word): Alfred CorticalMesh + SAH beacon + Yellow library/KG/learnings.
    # ONLY compiled+validated plans with same lane/target + cosine>=0.90 + Jaccard>=0.55 + Hamming<=140 bypass.
    hit = precedent.lookup_validated_plan(card)
    if hit is not None:
        return hit
    if card.get("_operator_retest"):
        rag_hint = ""  # 2026-12-23: retests follow the card spec only
        lib_hint = ""
        recalled = ""
    else:
        lib_hint = precedent.library_context(card)
        recalled = ((lib_hint + "\n\n") if lib_hint else "") + organs.recall_similar_experiments(card, k=3)
    laws = "\n".join(f"- {law}" for law in organs.GEOMATH_LAWS)
    # Static-first ordering (2026-12-18 Living Cheatsheet): constitution + output contract FIRST
    # (identical across cards -> llama.cpp prefix cache hit), dynamic card brief LAST (recency).
    payload = (
        "GEOMATH CONSTITUTION (your hypothesis MUST obey all 3 laws and name the primary law it exploits):\n" + laws
        + "\n\nAdd two keys to your JSON: \"geomath_law\": \"LAW-GEOMATH-1|2|3 — how this obeys all three\", "
          "\"not_a_grave_because\": \"why this is not a repeat of a recalled/graveyard failure\". "
          "Output ONLY the strict 9-key JSON plan object (no prose)."
        + ("\n\nFULL VECTOR RAG (SemanticMemory / YPEngine library recall):\n" + rag_hint if rag_hint else "")
        + "\n\nRECALLED SIMILAR PAST EXPERIMENTS + VALIDATED CGT MATH LENSES (from Yellow's own memory):\n" + recalled
        + "\n\nRECENT LAB NOTEBOOK LESSONS (do not repeat failed approaches unchanged):\n" + (load_notebook_lessons() if not card.get("_operator_retest") else "(operator retest: follow the RIVAL MECHANISM CARD only; notebook precedents intentionally withheld)")
        + "\n\nRIVAL MECHANISM CARD:\n" + json.dumps(brief, ensure_ascii=False)
    )
    clean_payload = organs.sanitize_for_llm(payload)
    raw_plan = lc.consult("scientist_plan", clean_payload)
    lc._remember_generation("scientist_plan", clean_payload, raw_plan)
    plan = _parse_json(raw_plan)
    if plan.get("_skip"):
        return plan
    plan["recalled_context"] = recalled[:800]
    plan["geomath_law"] = str(plan.get("geomath_law", ""))[:300]
    plan["not_a_grave_because"] = str(plan.get("not_a_grave_because", ""))[:300]
    lane = "build" if plan.get("lane") == "build" else "query"
    files = [f for f in (plan.get("target_files") or []) if is_allowed_target(f)]
    if not files:
        suggested = card.get("target_rust_file")
        files = [suggested if is_allowed_target(suggested)
                 else ("src/bin/pq_vamana.rs" if lane == "build" else "src/bin/glove_engine.rs")]
    files = files[:2]  # keep blast radius small
    # 2026-12-23 council fix A: build lane may target any allowed file (the old clamp forced
    # every build-lane card onto pq_vamana.rs, breaking glove2_kernel.rs kernel cards).
    files = [f for f in files if is_allowed_target(f)] or files
    plan["lane"] = lane
    if card.get("_operator_retarget") and is_allowed_target(card.get("target_rust_file", "")):
        files = [card["target_rust_file"]]  # 2026-12-23: operator retest clamps to the re-scoped target
    plan["target_files"] = files
    ef = int(plan.get("primary_ef") or (512 if lane == "query" else 512))
    plan["primary_ef"] = ef if ef in (128, 256, 512, 1024, 2048, 5120) else 512
    plan["hypothesis"] = str(plan.get("hypothesis", ""))[:500]
    plan["custom_test"] = str(plan.get("custom_test", ""))[:400]
    precedent.store_draft(card, plan)
    return plan


def review_experiment(card: dict, plan: dict, patch_text: str, res: dict) -> dict:
    """Step C: independent Reviewer #2 audits diff + custom test + measured numbers."""
    brief = {
        "lever": card.get("name"), "rival": card.get("rival"),
        "hypothesis": plan.get("hypothesis"), "lane": plan.get("lane"),
        "custom_test_required": plan.get("custom_test"),
        "invariants": plan.get("invariants"),
        "geomath_law": plan.get("geomath_law"),
        "not_a_grave_because": plan.get("not_a_grave_because"),
        "measured": {k: res.get(k) for k in (
            "verdict", "win_ef", "speedup", "pair_speedup_median", "qps_base", "qps_new", "recall_base", "recall_new",
            "fnv_same", "ladder", "build_base_s", "build_new_s", "rss_base_mb", "rss_new_mb",
            "graph_bytes_base", "graph_bytes_new")},
        "ruler_health": res.get("ruler_health"),
        "cgt_generalization_gate": (res.get("gates") or {}).get("generalization"),
        "unified_diff": patch_text[:8000],
    }
    payload = (
        ("You are REVIEWER #2 (adversarial systems + ANN researcher). PRE-BENCHMARK PATCH AUDIT (no measured numbers yet — do NOT reject for missing numbers). "
         "REJECT only if: (1) the required custom #[test] is missing or vacuous, (2) the patch special-cases "
         "calibration queries/data or hardcodes answers, (3) it weakens tie-breaking/visited-set/recall "
         "invariants, or (4) the patch is malformed/truncated/incomplete. Otherwise ACCEPT. "
         if res.get("status") == "pre_bench_audit" else
         "You are REVIEWER #2 (adversarial systems + ANN researcher). Audit this sandbox experiment. "
         "REJECT if: (1) the required custom #[test] is missing or vacuous, (2) the diff special-cases "
         "calibration queries/data or hardcodes answers, (3) it weakens tie-breaking/visited-set/recall "
         "invariants, (4) any ef-ladder rung drops recall >0.002 without a justified matched-recall gain, "
         "or (5) a build-lane speedup degrades graph recall. Otherwise ACCEPT. ")
        + "Output ONLY strict JSON: {\"verdict\": \"ACCEPT\"|\"REJECT\", \"reason\": \"...\", \"followup\": \"...\"}.\n\n"
        + json.dumps(brief, ensure_ascii=False)
    )
    try:
        rev = _parse_json(lc.consult("mechanism_judge", organs.sanitize_for_llm(payload)))
        rev["verdict"] = "ACCEPT" if str(rev.get("verdict", "")).upper().startswith("ACCEPT") else "REJECT"
        rev["reason"] = str(rev.get("reason", ""))[:500]
        rev["followup"] = str(rev.get("followup", ""))[:300]
        return rev
    except Exception as e:
        # Fail closed on WIN: if Reviewer #2 cannot be reached, never declare an unreviewed win
        return {"verdict": "REJECT", "reason": f"reviewer unavailable ({e!r})", "followup": "retry review"}


def append_lab_notebook(card: dict, plan: dict, res: dict, review: dict):
    """Step D: durable scientific memory — read back into future design_experiment calls."""
    NOTEBOOK.parent.mkdir(parents=True, exist_ok=True)
    if not NOTEBOOK.exists():
        NOTEBOOK.write_text("# Yellow Scientist Lab Notebook\n\nEvery experiment: Hypothesis -> Custom Test -> Measured A/B -> Reviewer #2 -> Lesson.\n")
    ladder = res.get("ladder") or []
    lad_s = "; ".join(f"ef={r.get('ef')}: {r.get('qps_base')}->{r.get('qps_new')} QPS ({r.get('speedup')}x, R {r.get('recall_base')}->{r.get('recall_new')})"
                      for r in ladder) or "build-lane"
    if plan.get("lane") == "build":
        measured = (f"build {res.get('build_base_s')}s -> {res.get('build_new_s')}s, "
                    f"RSS {res.get('rss_base_mb')}->{res.get('rss_new_mb')} MB, "
                    f"R@100 {res.get('recall_base')}->{res.get('recall_new')}, QPS {res.get('qps_base')}->{res.get('qps_new')}")
    else:
        measured = lad_s
    lesson = review.get("reason") or res.get("error") or res.get("verdict") or res.get("stage") or ""
    entry = (
        f"\n## {time.strftime('%Y-%m-%d %H:%M:%S')} — {card.get('name')} ({card.get('rival')}) -> {res.get('campaign_verdict', res.get('verdict'))}\n"
        f"- **Lever:** `{card.get('name')}` ({plan.get('lane')} lane, {', '.join(plan.get('target_files', []))})\n"
        f"- **Hypothesis:** {plan.get('hypothesis')}\n"
        f"- **Custom test:** {plan.get('custom_test')}\n"
        f"- **Measured:** {measured} [MEASURED: Xeon Silver 4216 VM / GloVe-200 / 3-pair median]\n"
        f"- **Reviewer #2:** {review.get('verdict')} — {review.get('reason')}\n"
        f"- **Lesson:** {str(lesson)[:400]}\n"
        f"- **Next mutation:** {review.get('followup', '')}\n"
    )
    with NOTEBOOK.open("a") as f:
        f.write(entry)
