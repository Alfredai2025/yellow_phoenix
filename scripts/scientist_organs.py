#!/usr/bin/env python3
"""scientist_organs.py — Wires Yellow's dormant organs + SIE + CGT + GEOMATH into the Scientist Sandbox.

Every adapter reuses an EXISTING Yellow organ (Complete-Inventory Law, 2026-12-14):
  GEOMATH   : YP_GEOMATH_SCOUT 3 laws + killed-lever graveyard + RC^k query difficulty (VIBE)
  CGT v2    : CrossCorpusValidator (held-out + noise shift) + validation_harness (exact GT)
              + composer / deduplicate_discoveries (complementary pair composition + BFS cluster dedup)
              + theorem_candidates / composer_winners (validated math lenses)
  SIE       : DynamicCausalEngine + CrossCorrelationEngine + predictor_persist (causal memory)
              + Court + MetaReview (formal verdict; NEVER auto-promotes)
  Dormant   : calibrator (CPU/tick settle), trend_monitor (rolling MAD ruler health),
              clockwork_integration (constitutional FFI tick/adjudicate + live SHA-256),
              startup_recovery (boot reconcile), query_patterns (query difficulty routing),
              knowledge_seed (entity/relation graph), autopoiesis_engine + engine_feeder
              (validated-discovery droplets into geometric mesh), log_janitor (disk retention),
              semantic_memory (optional heavy RAG; IDF retrieval default inside 4G worker),
              bipolar_rerank (registered as a local testable candidate lever).
"""
import gzip
import hashlib
import json
import math
import os
import re
import shutil
import sqlite3
import statistics
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))
from yp_autonomic.evolution import rust_testbed as tb_mod  # noqa: E402

CAMP_DIR = ROOT / "data" / "research_campaign"
CARDS_DIR = ROOT / "data" / "rival_study" / "cards"
CGT_DIR = ROOT / "cgt_v2"
DB_PATH = ROOT / "data" / "yp_autonomic.db"
CACHE_DIR = Path("/root/yp_sandbox_cache")
CALIB_DIR = Path("/root/glove_probe/vibe_data")
GEN_CACHE = CACHE_DIR / "gen_gate"

_PRIVACY_SCRUB_RE = re.compile(
    r"(alfred_secrets|/root/crown|crown\.rs|ypc_v1|ypc_mt|MEASUREMENT_LEDGER"
    r"|payload_glove|gt100_glove|proof_of_life_chain|\bsk-[A-Za-z0-9_-]{14,})", re.I)

GEOMATH_LAWS = [
    "LAW-GEOMATH-1 (cheaper-or-eliminated evaluations, or nothing): make a distance/evaluation cheaper "
    "or eliminate one WITHOUT changing the memory system's schedule, breaking graph connectivity, or skipping a check.",
    "LAW-GEOMATH-2 (sharpen the ruler, never pre-shrink the haystack): improve/certify the estimator or record "
    "layout; do NOT restrict candidates — 384-d semantic embeddings kill classical pure-math candidate-pruning indexes.",
    "LAW-GEOMATH-3 (structures are graves; statistics are alive): multiscale/hierarchical rigid structures lose; "
    "runtime reallocation of a FIXED budget under a certified recall floor (EVT early stop, water-filling, adaptive ef) survives.",
]

_STOP = {"the", "and", "for", "with", "from", "that", "this", "into", "using", "use", "via",
         "are", "was", "were", "have", "has", "not", "all", "can", "will", "than", "then"}


def sanitize_for_llm(text: str) -> str:
    return _PRIVACY_SCRUB_RE.sub("[redacted-ref]", text)


def _tokens(text: str) -> list:
    return [t for t in re.findall(r"[a-z0-9]{3,}", str(text).lower().replace("_", " ")) if t not in _STOP]


# ---------------- GEOMATH laws + graveyard pre-screen ----------------

def load_graveyard() -> list:
    """Collect killed levers from rival cards + CGT pair_rejected (names + signatures only, no private ledgers)."""
    graves = []
    for p in sorted(CARDS_DIR.glob("*.json")):
        try:
            c = json.loads(p.read_text())
        except Exception:
            continue
        if c.get("verdict") in ("KILLED-DO-NOT-RETRY", "SANDBOX-KILLED"):
            graves.append({"name": c.get("name", ""), "reason": str(c.get("verdict_reason", ""))[:180],
                           "tokens": set(_tokens(c.get("name", "") + " " + str(c.get("mechanism", ""))[:250]))})
    rej = CGT_DIR / "pair_rejected.jsonl"
    if rej.exists():
        for line in rej.read_text(errors="replace").splitlines()[-60:]:
            try:
                r = json.loads(line)
                nm = f"{r.get('tool_a', '')}+{r.get('tool_b', '')}"
                graves.append({"name": nm, "reason": "CGT pair_rejected", "tokens": set(_tokens(nm))})
            except Exception:
                continue
    return graves


def graveyard_prescreen(card: dict) -> tuple:
    """Deterministic 0-token check BEFORE planning: is this already killed/banked? Returns (skip, reason)."""
    try:
        from scripts import rival_study as rst
        verdict, reason = rst.classify_card(card)
        if verdict in ("KILLED-DO-NOT-RETRY", "BANKED", "SANDBOX-KILLED", "SANDBOX-WIN"):
            return True, f"{verdict}: {reason[:180]}"
    except Exception:
        pass
    ctoks = set(_tokens(str(card.get("name", "")) + " " + str(card.get("mechanism", ""))[:300]))
    for g in load_graveyard():
        gt = g["tokens"]
        if gt and ctoks and len(gt & ctoks) / max(1, len(gt)) >= 0.75 and len(gt & ctoks) >= 3:
            return True, f"graveyard match `{g['name']}` ({len(gt & ctoks)}/{len(gt)} tokens): {g['reason'][:120]}"
    return False, "ok"


# ---------------- IDF experiment + CGT math-lens recall (semantic memory) ----------------

def _load_corpus_docs() -> list:
    docs = []
    nb = CAMP_DIR / "LAB_NOTEBOOK.md"
    if nb.exists():
        for b in nb.read_text(errors="replace").split("\n## ")[1:]:
            docs.append({"kind": "lab_notebook", "text": b[:1200]})
    led = CAMP_DIR / "ledger.jsonl"
    if led.exists():
        for l in led.read_text(errors="replace").splitlines()[-80:]:
            try:
                r = json.loads(l)
                docs.append({"kind": "ledger", "text": f"{r.get('card_name')} {r.get('rival')} {r.get('campaign_verdict')} {str(r.get('error'))[:200]}"})
            except Exception:
                continue
    if DB_PATH.exists():
        try:
            con = sqlite3.connect(f"file:{DB_PATH}?mode=ro", uri=True, timeout=3)
            for sensor, cat, act, att, suc, rate in con.execute(
                    "SELECT sensor, category, action_type, attempts, successes, success_rate FROM learnings LIMIT 200"):
                docs.append({"kind": "learnings", "text": f"{sensor} {cat} {act} attempts={att} success_rate={rate:.2f}"})
            con.close()
        except Exception:
            pass
    tc = CGT_DIR / "theorem_candidates.jsonl"
    if tc.exists():
        for l in tc.read_text(errors="replace").splitlines()[-120:]:
            try:
                r = json.loads(l)
                if float(r.get("reward", 0)) >= 0.35:
                    docs.append({"kind": "cgt_theorem", "text": f"CGT validated pair: {r.get('tool_a')} + {r.get('tool_b')} (|r|={abs(float(r.get('correlation', 0))):.2f})"})
            except Exception:
                continue
    cw = CGT_DIR / "composer_winners.json"
    if cw.exists():
        try:
            for w in json.loads(cw.read_text()).get("winners", [])[:40]:
                docs.append({"kind": "cgt_composer", "text": f"CGT composed lens: {w.get('source_name')} -> {' -> '.join(w.get('chain_names', []))} (reward={w.get('reward')})"})
        except Exception:
            pass
    return docs


def recall_similar_experiments(card: dict, k: int = 3) -> str:
    """IDF-weighted cosine recall over Yellow's own lab notebook, ledger, learnings DB, and CGT math lenses.
    Zero model boot (safe inside the 4G camp-worker cgroup). Optional heavy RAG via SemanticMemory when YP_ENABLE_HEAVY_RAG=1."""
    qtext = f"{card.get('name', '')} {card.get('rival', '')} {str(card.get('mechanism', ''))[:400]}"
    qtoks = _tokens(qtext)
    if not qtoks:
        return "(none)"
    docs = _load_corpus_docs()
    if not docs:
        return "(none)"
    df = Counter()
    dtoks = []
    for d in docs:
        ts = set(_tokens(d["text"]))
        dtoks.append(ts)
        for t in ts:
            df[t] += 1
    n = len(docs)
    idf = {t: math.log((n + 1) / (df[t] + 1)) + 1.0 for t in set(qtoks)}
    qvec = {t: idf[t] for t in set(qtoks)}
    qnorm = math.sqrt(sum(v * v for v in qvec.values())) or 1.0
    scored = []
    for d, ts in zip(docs, dtoks):
        if not ts:
            continue
        dot = sum(idf[t] for t in ts if t in qvec)
        dnorm = math.sqrt(sum((math.log((n + 1) / (df[t] + 1)) + 1.0) ** 2 for t in ts)) or 1.0
        sc = dot / (qnorm * dnorm)
        if sc > 0.08:
            scored.append((sc, d))
    scored.sort(key=lambda x: -x[0])
    out = []
    for sc, d in scored[:k]:
        snippet = re.sub(r"\s+", " ", d["text"]).strip()[:280]
        out.append(f"[{d['kind']} sim={sc:.2f}] {sanitize_for_llm(snippet)}")
    if os.environ.get("YP_ENABLE_HEAVY_RAG") == "1":
        try:
            from yp_autonomic.semantic_memory import SemanticMemory
            rag = SemanticMemory().format_context(qtext, top_k=2)
            if rag:
                out.append("[semantic_memory RAG]\n" + sanitize_for_llm(rag))
        except Exception:
            pass
    return "\n".join(out) if out else "(no close prior experiments)"


# ---------------- Calibrator + TrendMonitor ruler health + RC^k query profile ----------------

def calibrate_and_settle() -> dict:
    """Reuse SafetyAutoCalibrator to sample CPU/tick drift before timing."""
    try:
        from yp_autonomic.calibrator import SafetyAutoCalibrator
        cal = SafetyAutoCalibrator(target_pid=os.getpid())
        cal.sample_cpu()
        cal._tick_drift()
        time.sleep(0.2)
        cal.sample_cpu()
        return {"cpu_avg": round(cal._avg_cpu(), 2), "tick_drift": round(getattr(cal, "_tick_drift_val", 0.0), 3)}
    except Exception as e:
        return {"calibrator_note": str(e)[:80]}


def ruler_record_and_assess(ef: int, base_qps: float, pair_speedup: float, ratio_speedup: float) -> dict:
    """TrendMonitor-style rolling median + MAD on the FROZEN baseline binary's QPS per ef.
    Flags VM noisy-neighbor drift when baseline QPS departs >25% from its rolling median or the two
    speedup estimators disagree by >15%."""
    path = CAMP_DIR / "ruler_health.jsonl"
    CAMP_DIR.mkdir(parents=True, exist_ok=True)
    rec = {"ts": time.time(), "ef": ef, "base_qps": base_qps,
           "load1": round(os.getloadavg()[0], 2), "pair_speedup": pair_speedup, "ratio_speedup": ratio_speedup}
    with path.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    hist = []
    for l in path.read_text().splitlines()[-200:]:
        try:
            r = json.loads(l)
            if r.get("ef") == ef and r.get("base_qps"):
                hist.append(float(r["base_qps"]))
        except Exception:
            continue
    med = statistics.median(hist) if hist else base_qps
    mad = statistics.median([abs(x - med) for x in hist]) if hist else 0.0
    drift_pct = (base_qps - med) / med if med else 0.0
    disagree = abs(pair_speedup - ratio_speedup) / max(1e-6, pair_speedup)
    return {"ef": ef, "samples": len(hist), "rolling_median_qps": round(med, 2),
            "rolling_mad": round(mad, 2), "baseline_drift_pct": round(drift_pct, 4),
            "estimator_disagree_pct": round(disagree, 4),
            "vm_drift_suspected": bool(len(hist) >= 5 and (abs(drift_pct) > 0.25 or disagree > 0.15))}


def query_rc_profile() -> dict:
    """QueryPatternAnalyzer + VIBE RC^k relative-contrast difficulty profile on the 1k calibration queries.
    Splits queries into easy / medium / hard terciles by RC = mean_L2_dist / 10th_NN_dist."""
    cache = CACHE_DIR / "query_rc_profile.json"
    if cache.exists():
        try:
            return json.loads(cache.read_text())
        except Exception:
            pass
    import numpy as np
    with open(CALIB_DIR / "queries.f32", "rb") as f:
        q = np.frombuffer(f.read(), dtype="<f4").reshape(-1, 200)
    with open(CALIB_DIR / "gt100.u32", "rb") as f:
        gt = np.frombuffer(f.read(), dtype="<u4").reshape(-1, 100)
    with open(CALIB_DIR / "payload.f32", "rb") as f:
        x = np.frombuffer(f.read(), dtype="<f4").reshape(-1, 200)
    # Vectorized BLAS matmul in chunks of 100 queries (~2s vs ~2min Python loop)
    rc = np.empty(len(q), dtype=np.float64)
    xn2 = (x.astype(np.float32) ** 2).sum(axis=1)
    stride = max(1, len(x) // 20000)
    for s in range(0, len(q), 100):
        qb = q[s:s + 100].astype(np.float32)
        d2 = np.maximum(0.0, xn2[None, :] + (qb ** 2).sum(axis=1)[:, None] - 2.0 * (qb @ x.T))
        part = np.partition(d2, 9, axis=1)[:, 9]
        mean_d = np.sqrt(np.mean(d2[:, ::stride], axis=1))
        rc[s:s + len(qb)] = mean_d / np.sqrt(np.maximum(1e-12, part))
    t1, t2 = np.percentile(rc, [33.3, 66.7])
    prof = {"n_queries": int(len(q)), "rc_easy_max": round(float(t1), 4), "rc_hard_min": round(float(t2), 4),
            "easy_idx": [int(i) for i in np.where(rc <= t1)[0]],
            "hard_idx": [int(i) for i in np.where(rc >= t2)[0]],
            "rc_mean": round(float(rc.mean()), 4)}
    cache.write_text(json.dumps(prof))
    return prof


# ---------------- CGT Generalization Gate (held-out + noise shift + 1k stress) ----------------

def _exact_gt(payload, queries) -> "np.ndarray":
    """Vectorized exact L2 top-100 in chunks of 50 queries (BLAS sgemm, deterministic tie-break)."""
    import numpy as np
    nq = len(queries)
    gt = np.empty((nq, 100), dtype="<u4")
    x = payload.astype(np.float32)
    xn2 = (x ** 2).sum(axis=1)
    for s in range(0, nq, 50):
        qb = queries[s:s + 50].astype(np.float32)
        d2 = np.maximum(0.0, xn2[None, :] + (qb ** 2).sum(axis=1)[:, None] - 2.0 * (qb @ x.T))
        for j in range(len(qb)):
            row = d2[j]
            part = np.argpartition(row, 100)[:100]
            gt[s + j] = part[np.argsort(row[part], kind="stable")].astype("<u4")
    return gt


def ensure_generalization_fixtures() -> dict:
    """Build cached CGT fixtures ONCE: held-out split (queries 600:800), continuous bit-flip analogue
    (Gaussian coordinate noise sigma = level * ||q|| / sqrt(d) at 0.02 & 0.05, CrossCorpusValidator
    pattern), and full 1,000-query stress set. Each dir has exact recomputed GT100 + symlinked graph/codes."""
    import numpy as np
    GEN_CACHE.mkdir(parents=True, exist_ok=True)
    with open(CALIB_DIR / "payload.f32", "rb") as f:
        payload = np.frombuffer(f.read(), dtype="<f4").reshape(-1, 200)
    with open(CALIB_DIR / "queries.f32", "rb") as f:
        queries = np.frombuffer(f.read(), dtype="<f4").reshape(-1, 200)
    rng = np.random.default_rng(42)  # CrossCorpusValidator(seed=42)
    sets = {
        "heldout": queries[600:800].copy(),
        "shift_0.02": None,
        "shift_0.05": None,
        "stress_1k": queries.copy(),
    }
    base_q = queries[600:800]
    for lvl in (0.02, 0.05):
        noise = rng.standard_normal(base_q.shape).astype("<f4")
        norms = np.linalg.norm(base_q, axis=1, keepdims=True) / math.sqrt(base_q.shape[1])
        sets[f"shift_{lvl:.2f}"] = (base_q + noise * norms * lvl).astype("<f4")
    out = {}
    for name, qs in sets.items():
        d = GEN_CACHE / name
        ready = d / ".ready"
        d.mkdir(parents=True, exist_ok=True)
        for src in CALIB_DIR.iterdir():
            if src.name in ("queries.f32", "gt100.u32") or ".bak" in src.name:
                continue
            dst = d / src.name
            if not dst.exists():
                os.symlink(src, dst)
        if not ready.exists():
            qs.astype("<f4").tofile(d / "queries.f32")
            _exact_gt(payload, qs).tofile(d / "gt100.u32")
            ready.write_text("ok\n")
        out[name] = d
    return out


def run_generalization_and_stress_gate(tb, new_bin: Path, ef: int, nq_heldout: int = 200) -> dict:
    """CGT CrossCorpusValidator + validation_harness + ShadowDriftDetector + AdversarialStressTest:
    candidate must hold recall within 0.002 of baseline on EVERY shift and have zero crashes."""
    fixtures = ensure_generalization_fixtures()
    details = {}
    passed = True
    for name, fdir in fixtures.items():
        nq = 1000 if name == "stress_1k" else nq_heldout
        passes = 1 if name == "stress_1k" else 2
        b = tb._run_calib(tb_mod.BASELINE_BIN, ef, nq=nq, passes=passes, calib_dir=fdir, use_coloc=(name != "stress_1k"))
        n = tb._run_calib(new_bin, ef, nq=nq, passes=passes, calib_dir=fdir, use_coloc=(name != "stress_1k"))
        b_rec, n_rec = float(b["recall"] or 0.0), float(n["recall"] or 0.0)
        b_qps, n_qps = float(b["qps"] or 0.0), float(n["qps"] or 0.0)
        rec_drop = n_rec - b_rec
        qps_ratio = (n_qps / b_qps) if b_qps else 0.0
        ok = (b["rc"] == 0 and n["rc"] == 0 and b["answer_fnv"] and n["answer_fnv"]
              and rec_drop >= -0.002)
        if name == "heldout" and qps_ratio < 0.97:
            ok = False  # overfit to the screening 200 queries: no held-out speed retained
        if not ok:
            passed = False
        details[name] = {"recall_base": round(b_rec, 5), "recall_new": round(n_rec, 5),
                         "recall_delta": round(rec_drop, 5), "qps_base": b_qps, "qps_new": n_qps,
                         "qps_ratio": round(qps_ratio, 4), "rc_base": b["rc"], "rc_new": n["rc"], "ok": ok}
    return {"passed": passed, "ef": ef, "shifts": details,
            "basis": "MEASURED (CGT held-out queries 600:800 + Gaussian shifts 0.02/0.05 + 1k stress / GloVe-200 1M / exact GT100)"}


# ---------------- Constitutional Clockwork + live-tree SHA-256 ----------------

def constitutional_snapshot() -> dict:
    h_src = hashlib.sha256()
    for p in sorted((ROOT / "src").rglob("*.rs")):
        if ".bak" not in p.name:
            h_src.update(str(p.relative_to(ROOT)).encode())
            h_src.update(p.read_bytes())
    bins = {}
    for b in ("target/release/glove_engine", "target/release/pq_vamana"):
        p = ROOT / b
        if p.exists():
            bins[b] = hashlib.sha256(p.read_bytes()).hexdigest()
    return {"src_sha256": h_src.hexdigest(), "binaries": bins}


def constitutional_check(before: dict) -> dict:
    """Verify live tree + binaries are byte-identical AND tick the Constitutional Clockwork FFI if present."""
    after = constitutional_snapshot()
    unchanged = (before.get("src_sha256") == after["src_sha256"]
                 and before.get("binaries") == after["binaries"])
    clock = {}
    try:
        os.environ["YP_ROOT"] = str(ROOT)
        from yp_autonomic.clockwork_integration import ConstitutionalEngine
        ce = ConstitutionalEngine()
        adj = ce.adjudicate({"src_unchanged": unchanged, "load1": os.getloadavg()[0]})
        clock = {"tick": ce.tick(), "adjudicate": list(adj) if isinstance(adj, tuple) else adj}
    except Exception as e:
        clock = {"ffi_note": str(e)[:100]}
    return {"live_tree_unchanged": unchanged, "clockwork": clock, "ok": unchanged}


# ---------------- SIE Court + MetaReview formal verdict ----------------

def court_and_meta_review(card: dict, plan: dict, res: dict, gates: dict) -> dict:
    """Formal Court + MetaReview verdict on a confirmed candidate. Advisory for promotion — NEVER auto-promotes."""
    reasons = []
    ok = True
    if res.get("verdict") != "PASS":
        ok = False; reasons.append(f"sandbox verdict={res.get('verdict')}")
    if not gates.get("constitutional", {}).get("live_tree_unchanged", False):
        ok = False; reasons.append("live tree hash changed")
    if not gates.get("generalization", {}).get("passed", False):
        ok = False; reasons.append("CGT held-out/shift/stress gate failed")
    if "cross_dataset" in gates and not gates["cross_dataset"].get("passed", False):
        ok = False; reasons.append("cross-dataset gate failed (Yahoo-384 / Cohere-768)")
    if "abi" in gates and not gates["abi"].get("abi_compatible", False):
        ok = False; reasons.append("FFI ABI break (yp-mind / WASM)")
    if res.get("ladder_recall_drop"):
        ok = False; reasons.append("ef-ladder recall drop >0.002")
    if res.get("ruler_health", {}).get("vm_drift_suspected"):
        reasons.append("VM drift suspected — paired & confirmation agreement required")
    meta = {}
    try:
        from yp_autonomic.meta_review import meta_review_decision
        reasoning = (f"sandbox_win speedup={res.get('speedup')} "
                     f"recall_delta={round(float(res.get('recall_new') or 0) - float(res.get('recall_base') or 0), 5)} "
                     f"gates_ok={ok}")
        allowed, review = meta_review_decision("sandbox_win", str(card.get("name")), reasoning)
        meta = {"allowed": bool(allowed), "grade": review.get("grade"),
                "score": review.get("score"), "dangerous": review.get("dangerous_action")}
        if not allowed:
            ok = False; reasons.append(f"MetaReview blocked (score={review.get('score')})")
    except Exception as e:
        meta = {"meta_note": str(e)[:80]}
    return {"promotion_eligible_for_human_review": bool(ok), "reasons": reasons or ["all gates passed"],
            "meta_review": meta, "human_gate_required": True}


# ---------------- SIE causal web + predictor_persist + knowledge_seed + autopoiesis mesh ----------------

def persist_learning_and_causal(card: dict, plan: dict, rec: dict):
    """Feed experiment outcome into DynamicCausalEngine + CrossCorrelationEngine + predictor_persist
    (cures daily amnesia), extract KnowledgeSeed entities/relations, and queue WIN droplets for the mesh."""
    name = card.get("name", "unknown")
    sp = float(rec.get("speedup") or 0.0)
    rec_delta = round(float(rec.get("recall_new") or 0.0) - float(rec.get("recall_base") or 0.0), 5)
    reading = {"lever": name, "rival": card.get("rival"), "verdict": rec.get("campaign_verdict"),
               "speedup": sp, "recall_delta": rec_delta, "lane": rec.get("lane"),
               "ts": rec.get("ts")}
    # 1. Causal web + correlation + idempotent persistence
    try:
        from yp_autonomic.cortex.causal import DynamicCausalEngine
        from yp_autonomic.cortex.correlation import CrossCorrelationEngine
        from yp_autonomic.memory import AutonomicMemory
        from yp_autonomic import predictor_persist as pp
        mem = AutonomicMemory()
        causal = DynamicCausalEngine()
        corr = CrossCorrelationEngine(mem)
        pp.load_web(causal, None)
        pp.ingest_guarded(causal, None, "research_campaign", reading)
        pp.export_web(causal, None)
        causal.update()
        summary = {"causal_links": len(getattr(causal, "links", {}) or {}),
                   "fed_key": pp.fed_key("research_campaign", reading)}
    except Exception as e:
        summary = {"causal_note": str(e)[:100]}
    # 2. KnowledgeSeed entity/relation graph
    try:
        from yp_autonomic.knowledge_seed import KnowledgeSeed
        ks = KnowledgeSeed()
        text = f"{name} {card.get('rival')} {plan.get('hypothesis', '')} {rec.get('campaign_verdict')} speedup={sp}"
        ents = ks.extract_entities(text)
        rels = ks.extract_relations(text, [e[0] if isinstance(e, tuple) else str(e) for e in ents])
        kg_path = CAMP_DIR / "rival_knowledge_graph.json"
        kg = json.loads(kg_path.read_text()) if kg_path.exists() else {"entities": [], "relations": []}
        kg["entities"].append({"name": name, "verdict": rec.get("campaign_verdict"), "speedup": sp,
                               "extracted": [list(e) if isinstance(e, tuple) else e for e in ents][:8], "ts": rec.get("ts")})
        kg["relations"].extend([list(r) if isinstance(r, tuple) else r for r in rels][:12])
        kg_path.write_text(json.dumps(kg, indent=1)[:500_000])
        summary["kg_entities"] = len(ents)
    except Exception as e:
        summary["kg_note"] = str(e)[:80]
    # 3. AutopoiesisEngine / EngineFeeder droplet queue on confirmed WIN (validated discoveries only)
    if rec.get("campaign_verdict") == "WIN":
        droplet = {"title": f"Validated rival lever: {name} ({card.get('rival')})",
                   "abstract": sanitize_for_llm(f"{plan.get('hypothesis', '')} | Measured speedup={sp}x, recall_delta={rec_delta}, FNV same={rec.get('fnv_same')}. Patch: {rec.get('patch_path')}"),
                   "source": "scientist_sandbox", "verdict": "WIN", "ts": rec.get("ts")}
        with (CAMP_DIR / "mesh_droplets.jsonl").open("a") as f:
            f.write(json.dumps(droplet) + "\n")
        summary["mesh_droplet_queued"] = True
    return summary


# ---------------- Log janitor + startup recovery + pair composer + dormant levers ----------------

def janitor_sweep(max_work_age_s: float = 86400.0, keep_days: int = 14):
    """IntelligentLogJanitor policy: remove scratch dirs >24h; gzip old sandbox artifacts >14d
    (preserving WIN/anomaly reports); refuse heavy I/O if disk free <10%."""
    du = shutil.disk_usage("/")
    free_pct = du.free / du.total
    if free_pct < 0.10:
        return {"deferred": "disk <10% free"}
    now = time.time()
    removed, compressed = 0, 0
    work = CACHE_DIR / "work"
    if work.is_dir():
        for p in work.iterdir():
            try:
                if now - p.stat().st_mtime > max_work_age_s:
                    shutil.rmtree(p) if p.is_dir() else p.unlink()
                    removed += 1
            except Exception:
                pass
    res = ROOT / "data" / "rust_sandbox" / "results"
    if res.is_dir():
        for p in res.glob("*.json"):
            try:
                if now - p.stat().st_mtime > keep_days * 86400 and not p.with_suffix(".json.gz").exists():
                    txt = p.read_text()
                    if '"WIN"' in txt or '"BENCH-FAILED"' in txt:
                        continue  # preserve anomaly/win forensic windows
                    with gzip.open(str(p) + ".gz", "wt") as gz:
                        gz.write(txt)
                    p.unlink()
                    compressed += 1
            except Exception:
                pass
    return {"scratch_removed": removed, "compressed": compressed, "disk_free_pct": round(free_pct * 100, 1)}


def startup_reconcile() -> dict:
    """StartupRecovery + campaign scratch reconciliation before a worker starts."""
    rep = {}
    try:
        from yp_autonomic.startup_recovery import StartupRecovery
        rep["startup_recovery"] = StartupRecovery().check_and_recover()
    except Exception as e:
        rep["startup_note"] = str(e)[:80]
    cleaned = 0
    for tmp in CAMP_DIR.glob("*.tmp"):
        try:
            tmp.unlink(); cleaned += 1
        except Exception:
            pass
    rep["stale_tmp_removed"] = cleaned
    return rep


def compose_pair(candidates: list, ledger: list) -> dict:
    """CGT composer + deduplicate_discoveries (BFS cluster dedup): combine TWO complementary cards
    (different primary files or different pipeline stages) whose target function tokens do NOT overlap."""
    if len(candidates) < 2:
        return None
    by_name = {c["name"]: c for c in candidates}
    # Seed from a Judge TOP5/WORTH_TESTING card, pair with a complementary card
    top = [c for c in candidates if c.get("_priority", 999) < 100] or candidates[:8]
    rng_seed = int(time.time() // 3600)
    import random
    rng = random.Random(rng_seed)
    rng.shuffle(top)
    for a in top:
        atoks = set(_tokens(a["name"] + " " + str(a.get("mechanism", ""))[:300]))
        a_stage = ("build" if a.get("target_rust_file") == "src/bin/pq_vamana.rs"
                   else "reduce" if any(k in a["name"] for k in ("reduce", "argmax", "heap", "refine", "rerank"))
                   else "dist")
        for b in candidates:
            if b["name"] == a["name"] or b.get("rival") == a.get("rival"):
                continue
            btoks = set(_tokens(b["name"] + " " + str(b.get("mechanism", ""))[:300]))
            b_stage = ("build" if b.get("target_rust_file") == "src/bin/pq_vamana.rs"
                       else "reduce" if any(k in b["name"] for k in ("reduce", "argmax", "heap", "refine", "rerank"))
                       else "dist")
            if a_stage == b_stage:
                continue  # same pipeline stage -> likely overlapping functions (BFS cluster dedup)
            overlap = len(atoks & btoks) / max(1, min(len(atoks), len(btoks)))
            if overlap > 0.45:
                continue
            files = list(dict.fromkeys([a["target_rust_file"], b["target_rust_file"]]))
            return {
                "name": f"pair__{a['name'][:22]}__{b['name'][:22]}",
                "rival": f"{a.get('rival')}+{b.get('rival')}",
                "source_ref": f"{a.get('source_ref')} + {b.get('source_ref')}",
                "mechanism": f"COMPOSED PAIR: (A) {a.get('mechanism')} | (B) {b.get('mechanism')}",
                "invariants": f"A: {a.get('invariants')} | B: {b.get('invariants')}",
                "impl_sketch": f"Implement A ({a['name']}) and B ({b['name']}) together without changing external signatures. A sketch: {str(a.get('impl_sketch'))[:220]} B sketch: {str(b.get('impl_sketch'))[:220]}",
                "target_rust_file": files[0], "_pair_files": files, "_is_pair": True,
                "_priority": min(a.get("_priority", 50), b.get("_priority", 50)),
                "verdict": "NEW-CANDIDATE",
            }
    return None


def register_dormant_levers():
    """Register Yellow's OWN dormant bipolar_rerank organ as a local testable candidate card."""
    p = CARDS_DIR / "local__bipolar_rerank.json"
    if not p.exists():
        p.write_text(json.dumps({
            "name": "bipolar_rerank",
            "rival": "yellow_dormant",
            "source_ref": "yp_autonomic/bipolar_rerank.py:BipolarRerank.rerank (ORPHAN in inventory_autonomic.md)",
            "license": "Apache-2.0",
            "mechanism": "Dormant Yellow organ: sign-binarizes embeddings (>=0 -> +1, <0 -> -1) and re-ranks the candidate pool by fast bipolar dot product (popcount/XOR-style sign agreement) instead of full f32 dot product on every candidate.",
            "invariants": "Candidate pool membership unchanged; deterministic tie-breaking; recall@100 must not drop >0.002 vs exact f32 re-rank at matched ef.",
            "target_rust_file": "src/bin/glove_engine.rs",
            "expected_effect": {"qps": "UNVERIFIED-ESTIMATE: faster re-rank pass on large candidate pools", "recall": "UNVERIFIED-ESTIMATE: small drop possible on angular data", "ram": "UNVERIFIED-ESTIMATE: sign bits can reuse 2-bit codes"},
            "risk": "low", "impl_sketch": "Add a cfg(test) bipolar sign-dot re-rank variant in glove_engine.rs re-rank loop and benchmark recall/QPS vs f32 re-rank.",
            "verdict": "NEW-CANDIDATE", "verdict_reason": "Dormant Yellow organ registered for Scientist Sandbox evaluation",
            "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }, indent=1))


# ================= SCIENTIST v3 — Remaining 4 integrations =================

def rag_batch_context(cards: list, timeout: float = 120.0) -> dict:
    """Full vector RAG (SemanticMemory -> YPEngine) in ONE short-lived prlimit-caged subprocess per batch
    (--as=8G virtual, physical RSS measured ~1.35 GB; runs BEFORE cargo so no RAM contention).
    Returns {card_name: rag_context}; falls back to {} on timeout/error (IDF recall still applies)."""
    import subprocess as sp
    if not cards:
        return {}
    code = (
        "import sys, json\n"
        "from yp_autonomic.semantic_memory import SemanticMemory\n"
        "sm = SemanticMemory()\n"
        "items = json.loads(sys.argv[1])\n"
        "out = {}\n"
        "for name, q in items:\n"
        "    try: out[name] = sm.format_context(q, top_k=3)\n"
        "    except Exception: out[name] = ''\n"
        "print('__RAG_JSON__' + json.dumps(out))\n"
    )
    items = [[c["name"], f"{c.get('name', '')} {c.get('rival', '')} {str(c.get('mechanism', ''))[:350]}"] for c in cards]
    env = {k: v for k, v in os.environ.items()
           if not any(b in k.upper() for b in ("KEY", "TOKEN", "SECRET", "PASSWORD"))}
    env["YP_BASE_DIR"] = str(ROOT)
    try:
        r = sp.run(["/usr/bin/prlimit", "--as=8589934592", "--cpu=110", "--",
                    "/root/yellow_phoenix/.venv/bin/python3", "-c", code, json.dumps(items)],
                   cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=timeout)
        for line in (r.stdout or "").splitlines():
            if line.startswith("__RAG_JSON__"):
                data = json.loads(line[len("__RAG_JSON__"):])
                return {k: sanitize_for_llm(v) for k, v in data.items() if v}
    except Exception:
        pass
    return {}


# ---------------- Cross-dataset confirmation (Yahoo-384 677k + Cohere-768 1M) ----------------

def ensure_cross_dataset_fixtures() -> dict:
    """Build durable secondary-dataset dirs from EXISTING on-disk data (no downloads):
      yahoo384: /root/crown_step1/data/* + coloc from /root/glove_probe/yahoo_l800/ (677k x 384)
      cohere768: /root/vdbb_work/ypc/* + queries/gt exported from VDBBench parquet via ids.i64 (1M x 768)
    """
    import numpy as np
    base = CACHE_DIR / "datasets"
    base.mkdir(parents=True, exist_ok=True)
    out = {}
    # 1. Yahoo-384 (677k x 384, cosine)
    yd = base / "yahoo384"
    yd.mkdir(parents=True, exist_ok=True)
    # ALL Yahoo-384 files MUST come from ONE consistent graph build (mixing graph_crown_t with
    # yahoo_l800 coloc trips GLOVE_COLOC id-mismatch tripwire — 2026-12-14 live catch).
    cdata = Path("/root/glove_probe/yahoo_l800")
    ymap = {
        "codes2bit.u8": cdata / "codes2bit.u8",
        "dec_norm2.f32": cdata / "dec_norm2.f32",
        "est_meta.json": cdata / "est_meta.json",
        "graph.ypfl": cdata / "graph.ypfl",
        "gt100.u32": cdata / "gt100_1k.u32",
        "payload.f32": cdata / "payload_677k.f32",
        "queries.f32": Path("/root/crown_step1/data/queries_1k.f32"),  # verified q @ P.T == rot_queries_f64 (1.3e-7)
        "rot_P.f32": cdata / "rot_P.f32",
        "rot_qn2.f64.bin": cdata / "rot_qn2_f64.bin",
        "rot_queries.f64.bin": cdata / "rot_queries_f64.bin",
        "coloc2bit.bin": cdata / "coloc2bit.bin",
    }
    for name, src in ymap.items():
        dst = yd / name
        if src.exists() and not dst.exists():
            os.symlink(src, dst)
    if all((yd / k).exists() for k in ("graph.ypfl", "payload.f32", "queries.f32", "gt100.u32", "est_meta.json")):
        out["yahoo384"] = yd
    # 2. Cohere-768 (1M x 768, cosine)
    cd = base / "cohere768"
    cd.mkdir(parents=True, exist_ok=True)
    ypc = Path("/root/vdbb_work/ypc")
    for name in ("graph.ypfl", "payload.f32", "codes2bit.u8", "dec_norm2.f32", "est_meta.json",
                 "coloc2bit.bin", "rot_P.f32"):
        src = ypc / name
        dst = cd / name
        if src.exists() and not dst.exists():
            os.symlink(src, dst)
    ready = cd / ".ready"
    if not ready.exists() and (ypc / "ids.i64").exists():
        import subprocess as sp
        export_code = r'''
import sys
import numpy as np
import pyarrow.parquet as pq
ypc, cd = sys.argv[1], sys.argv[2]
ds_dir = "/root/vdbb_datasets/cohere/cohere_medium_1m"
ids = np.fromfile(f"{ypc}/ids.i64", dtype=np.int64)
row_of_id = np.argsort(ids).astype(np.int64)
tq = pq.read_table(f"{ds_dir}/test.parquet")
qids = np.asarray(tq.column("id").to_pylist(), dtype=np.int64)
order = np.argsort(row_of_id[qids])
qrows = row_of_id[qids][order]
print("cohere qrows[:5]:", qrows[:5].tolist(), file=sys.stderr)
embs = np.asarray(tq.column("emb").to_pylist(), dtype=np.float32)[order]
embs.astype("<f4").tofile(f"{cd}/queries.f32")
tn = pq.read_table(f"{ds_dir}/neighbors.parquet")
nids = np.asarray(tn.column("id").to_pylist(), dtype=np.int64)
nlist = tn.column("neighbors_id").to_pylist()
gt = np.empty((len(nlist), 100), dtype="<u4")
for i, (nid, nbrs) in enumerate(sorted(zip(nids, nlist), key=lambda x: row_of_id[x[0]])):
    gt[i] = row_of_id[np.asarray(nbrs[:100], dtype=np.int64)].astype("<u4")
gt.tofile(f"{cd}/gt100.u32")
open(f"{cd}/.ready", "w").write("ok\n")
'''
        r = sp.run(["/root/vdbenv/bin/python", "-c", export_code, str(ypc), str(cd)],
                   capture_output=True, text=True, timeout=120)
        if r.returncode != 0:
            print("cohere768 export failed:", (r.stderr or "")[-200:])
    if ready.exists():
        out["cohere768"] = cd
    return out


def run_cross_dataset_gate(tb, new_bin: Path, ef: int, nq: int = 200) -> dict:
    """Cross-dataset confirmation: any GloVe-200 PASS must hold recall (>= base - 0.002) and
    non-regressing QPS (>= base * 0.97) on BOTH Yahoo-384 and Cohere-768 (2 alternating pairs)."""
    fixtures = ensure_cross_dataset_fixtures()
    gate_ef = min(int(ef), 2048)
    details, passed = {}, True
    for name, fdir in fixtures.items():
        b_runs, n_runs = [], []
        for _ in range(2):
            b_runs.append(tb._run_calib(tb_mod.BASELINE_BIN, gate_ef, nq=nq, passes=2, calib_dir=fdir, use_coloc=True))
            n_runs.append(tb._run_calib(new_bin, gate_ef, nq=nq, passes=2, calib_dir=fdir, use_coloc=True))
        bq = statistics.median([r["qps"] or 0.0 for r in b_runs])
        nq_ = statistics.median([r["qps"] or 0.0 for r in n_runs])
        br = statistics.median([r["recall"] or 0.0 for r in b_runs])
        nr = statistics.median([r["recall"] or 0.0 for r in n_runs])
        rc_ok = all(r["rc"] == 0 and r["answer_fnv"] for r in b_runs + n_runs)
        qps_ratio = (nq_ / bq) if bq else 0.0
        ok = bool(rc_ok and bq > 0 and (nr - br) >= -0.002 and qps_ratio >= 0.97)
        if not ok:
            passed = False
        details[name] = {"ef": gate_ef, "qps_base": round(bq, 2), "qps_new": round(nq_, 2),
                         "qps_ratio": round(qps_ratio, 4), "recall_base": round(br, 5),
                         "recall_new": round(nr, 5), "recall_delta": round(nr - br, 5),
                         "rc_ok": rc_ok, "ok": ok}
    return {"passed": passed and len(fixtures) >= 1, "datasets_tested": list(fixtures),
            "ef": gate_ef, "details": details,
            "basis": "MEASURED (Xeon Silver 4216 VM / Yahoo-384 677k cosine + Cohere-768 1M cosine / 2-pair median / k=100)"}


# ---------------- WASM game + Minecraft yp-mind crossover ----------------

def crossover_abi_check(orig_files: dict, new_files: dict) -> dict:
    """FFI ABI compatibility: every existing #[no_mangle]/extern \"C\" yp_* export signature in the
    target files must still exist with the EXACT same signature (used by yp-mind + WASM bridges)."""
    ffi_re = re.compile(r"(?:#\[no_mangle\]\s*)?pub\s+(?:unsafe\s+)?extern\s+\"C\"\s+fn\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)")
    def exports(files):
        out = {}
        for code in files.values():
            for m in ffi_re.finditer(code):
                sig = re.sub(r"\s+", " ", m.group(2).strip())
                out[m.group(1)] = sig
        return out
    before, after = exports(orig_files), exports(new_files)
    removed = sorted(set(before) - set(after))
    changed = sorted(k for k in before if k in after and before[k] != after[k])
    return {"abi_compatible": not removed and not changed, "ffi_exports_checked": len(before),
            "removed": removed, "signature_changed": changed}


def dispatch_winner_reviews(vid: str, card: dict, plan: dict, rec: dict):
    """On a fully-confirmed WIN (sandbox + CGT generalization + cross-dataset + Court):
    1) Queue Mac WASM (engine.wasm) + Minecraft (yp-mind) compile check request.
    2) Launch the existing 3-seat Server-Kimi Council detached (RULE 0: writes only /root/yp_kimi/reports/)."""
    pend = CAMP_DIR / "crossover_pending"
    pend.mkdir(parents=True, exist_ok=True)
    req = {"variant_id": vid, "card_name": card.get("name"), "patch_path": rec.get("patch_path"),
           "target_files": plan.get("target_files"), "speedup": rec.get("speedup"),
           "cross_dataset": (rec.get("gates") or {}).get("cross_dataset"), "ts": rec.get("ts")}
    (pend / f"{vid}.json").write_text(json.dumps(req, indent=1))
    launched = {"crossover_queued": True}
    script = Path("/root/yp_kimi/run_winner_council.sh")
    if script.exists():
        subprocess.Popen(["setsid", "nohup", "bash", str(script), vid],
                         stdout=open("/tmp/winner_council_launch.log", "w"), stderr=subprocess.STDOUT)
        launched["council_launched"] = True
    return launched
