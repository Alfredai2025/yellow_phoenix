#!/usr/bin/env python3
"""rival_study.py — Goal #26 (2026-12-13, user-approved Study + Cards).

Gives Yellow the skill to study PUBLIC rival ANN engines (repos + papers) and
extract cited Mechanism Cards + ranked engine-upgrade proposals.

Safety & cost laws:
  - STATIC READ ONLY: clones public allowlisted repos and reads text. NEVER runs
    rival build scripts, binaries, or tests on the host.
  - PRIVACY: every outbound chunk goes through llm_consult's _privacy_gate; our
    private files (crown.rs, ledgers, secrets) are NEVER read by this organ.
  - LOCAL DEDUP: banked/killed lever matching runs in pure Python on the card's
    own public fields (zero ledger text leaves the box).
  - BUDGET: respects llm_consult's 1M/day + 10M/month ceilings and pauses on cap.
  - NO LIVE ENGINE EDITS, NO UPLOADS: writes cards + GOAL26_REPORT.md only.
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))
from yp_autonomic import llm_consult as lc  # noqa: E402

STUDY_DIR = ROOT / "data" / "rival_study"
REPOS_DIR = ROOT / "data" / "rival_repos"
PAPERS_DIR = ROOT / "data" / "rival_papers"
CARDS_DIR = STUDY_DIR / "cards"
STATE_FILE = STUDY_DIR / "state.json"
REPORT_FILE = STUDY_DIR / "GOAL26_REPORT.md"
GOALS_FILE = ROOT / "data" / "curiosity_goals.jsonl"
MASTER_OFF = ROOT / "MASTER_OFF"
REPORT_COPY = Path("/root/yp_kimi/reports/GOAL26_RIVAL_STUDY_20261214.md")

MAX_CHUNKS_PER_RUN = int(os.environ.get("YP_RIVAL_MAX_CHUNKS", "12"))
MAX_FILES_PER_RIVAL = int(os.environ.get("YP_RIVAL_MAX_FILES", "12"))
# Hard Goal #26 token ceiling (user topped SiliconFlow to $12 total on 2026-12-13):
# ~2.5M Flash tokens ≈ a few tenths of a dollar; leaves >$11 untouched even in worst case.
GOAL26_TOKEN_BUDGET = int(os.environ.get("YP_GOAL26_TOKEN_BUDGET", "2500000"))
CHUNK_CHARS = 28_000
LOAD_CAP = float(os.environ.get("YP_FLUID_LOAD_CAP", "10"))

RIVALS = {
    "symphonyqg": {"url": "https://github.com/gouyt13/SymphonyQG.git", "license": "Apache-2.0"},
    "glass":      {"url": "https://github.com/zilliztech/pyglass.git", "license": "MIT"},
    "ngt":        {"url": "https://github.com/NGT-labs/NGT.git", "license": "Apache-2.0"},
    "pag":        {"url": "https://github.com/KejingLu-810/PAG.git", "license": "see-repo"},
    "diskann":    {"url": "https://github.com/microsoft/DiskANN.git", "license": "MIT"},
    "faiss":      {"url": "https://github.com/facebookresearch/faiss.git", "license": "MIT"},
    "vsag":       {"url": "https://github.com/antgroup/vsag.git", "license": "Apache-2.0"},
    "cuvs":       {"url": "https://github.com/NVIDIA/cuvs.git", "license": "Apache-2.0"},
}

SRC_EXT = {".cpp", ".cc", ".cxx", ".h", ".hpp", ".cu", ".cuh", ".rs"}
SKIP_DIRS = {".git", "build", "cmake-build-debug", "third_party", "thirdparty", "third",
             "external", "vendor", "tests", "test", "docs", "examples", "bench",
             "eigen", "spqrsupport", "suitesparse"}
HOT_WORDS = (
    "search", "query", "greedy", "beam", "walk", "prune", "robust", "alpha",
    "quant", "rabitq", "pq", "sq4", "sq8", "simd", "avx", "neon", "vnnI".lower(),
    "prefetch", "coloc", "layout", "pool", "heap", "rotate", "hadamard",
    "diversif", "select", "visited", "bitset", "cache", "mmap", "hugepage",
)

# Local graveyard / banked-lever rules (public mechanism keywords ONLY).
RULES = [
    ("KILLED-DO-NOT-RETRY", "LinearPool / sorted-array memmove pool lost every cell as MrPool (+1.5..6%)",
     ("linear_pool", "mrpool", "linear pool", "sorted array pool", "memmove pool")),
    ("KILLED-DO-NOT-RETRY", "Admission-triggered next-graph-row prefetch contradicted R1 law (13/13 cells)",
     ("admission prefetch", "prefetch on admission", "admission-triggered prefetch")),
    ("KILLED-DO-NOT-RETRY", "Multi-rotation sign voting caused walk false-ceiling recall collapse",
     ("sign voting", "multi-rotation sign", "multi rotation sign")),
    ("KILLED-DO-NOT-RETRY", "1-bit codes killed by walk false-ceiling; 4-bit E9 tied champion",
     ("1-bit code", "one-bit code", "4-bit code", "sq4 code")),
    ("BANKED", "Champion recipe already uses Heuristic-2 + SSG / occlusion angular prune",
     ("heuristic 2", "heuristic-2", "h2+ssg", "ssg prune", "angular prune", "occlusion prune", "heuristic_prune", "heuristic prune")),
    ("BANKED", "Two-pass build + refine and random/NN-descent init already in pq_vamana (passes=2)",
     ("iterative_build_with_refine", "random_init_graph", "random init")),
    ("BANKED", "Per-edge/per-node code colocation already banked (+34% solo, +47% w/ heap4; all-d Dec 13)",
     ("colocat", "colocated", "fused row", "per-edge code", "duplicate.*code.*neighbor", "inline.*code")),
    ("BANKED", "4-ary heap (heap4) already banked (+18.5% solo; built into greedy_dyn)",
     ("4-ary heap", "four-ary heap", "k-ary heap", "d-ary heap")),
    ("BANKED", "64B-aligned fused row (row64 / sc2rows) already banked",
     ("row64", "64-byte aligned row", "cache-line row", "sc2rows")),
    ("BANKED", "Transparent hugepages + pre-fault already armed bit-exact",
     ("hugepage", "madv_hugepage", "transparent huge")),
    ("BANKED", "Query-time prefetch depth autotuning already built (saturated at po=32)",
     ("autotun.*prefetch", "auto-tun.*prefetch", "prefetch.*distance.*tun")),
    ("BANKED", "ITQ rotation / Hadamard rotation already in champion encoder lineage",
     ("iterative quantization", "itq encoder", "hadamard rotation", "fast hadamard")),
]


def say(msg):
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] rival-study: {msg}", flush=True)


def load_state():
    if STATE_FILE.exists():
        try:
            return json.loads(STATE_FILE.read_text())
        except Exception:
            pass
    return {"processed": {}, "repos": {}, "pdfs": {}, "goal26_completed": False}


def save_state(st):
    tmp = STATE_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE_FILE)


_GENERIC_TOKENS = {"distance", "query", "search", "index", "vector", "vectors", "quant", "quantized",
                   "graph", "simd", "with", "from", "using", "based", "aware", "compute", "kernel"}


def _sandbox_memory_verdict(card):
    """Item 4 (2026-12-14): reuse sandbox-tested rival cards as organism memory —
    exact name match or >=60% distinctive-token overlap with a SANDBOX-KILLED / WIN card."""
    cards_dir = CARDS_DIR
    if not cards_dir.is_dir():
        return None
    name = str(card.get("name", "")).lower()
    text = json.dumps({k: card.get(k, "") for k in ("name", "mechanism", "impl_sketch")}).lower()
    toks = {t for t in re.findall(r"[a-z0-9]{4,}", text) if t not in _GENERIC_TOKENS}
    for p in cards_dir.glob("*.json"):
        try:
            old = json.loads(p.read_text())
        except Exception:
            continue
        v = old.get("verdict")
        if v not in ("SANDBOX-KILLED", "SANDBOX-WIN"):
            continue
        oname = str(old.get("name", "")).lower()
        if oname and oname == name:
            return v, f"Already tested in Rust sandbox ({old.get('sandbox_tested_at')}): {old.get('verdict_reason', '')[:140]}"
        otoks = {t for t in re.findall(r"[a-z0-9]{4,}", oname) if t not in _GENERIC_TOKENS}
        if otoks and toks and len(otoks & toks) / len(otoks) >= 0.6:
            return v, f"Matches sandbox-tested lever `{oname}` ({len(otoks & toks)}/{len(otoks)} tokens): {old.get('verdict_reason', '')[:120]}"
    return None


def classify_card(card):
    text = json.dumps({k: card.get(k, "") for k in ("name", "mechanism", "impl_sketch")}).lower()
    for verdict, reason, pats in RULES:
        for pat in pats:
            if re.search(pat, text):
                return verdict, reason
    mem = _sandbox_memory_verdict(card)
    if mem:
        return mem
    return "NEW-CANDIDATE", "Not in banked or killed lever registry — candidate for Rust sandbox evaluation"


def _goal26_tokens():
    """Sum mech_token tokens logged since Goal #26 started (class=mechanism_extract on Dec 13/14)."""
    total = 0
    if lc.TOKEN_LOG.exists():
        for line in lc.TOKEN_LOG.read_text().splitlines():
            try:
                r = json.loads(line)
                if r.get("class") == "mechanism_extract" and r.get("ts", "") >= "2026-12-13T16:17":
                    total += int(r.get("total_tokens", 0))
            except Exception:
                continue
    return total


def guard_ok():
    if MASTER_OFF.exists():
        return False, "MASTER_OFF present"
    try:
        if os.getloadavg()[0] > LOAD_CAP:
            return False, f"load1 > {LOAD_CAP}"
    except Exception:
        pass
    if lc._day_tokens() >= lc.DAILY_TOKEN_CAP:
        return False, "daily token cap reached"
    if lc._month_tokens() >= lc.MONTHLY_TOKEN_CAP:
        return False, "monthly token cap reached"
    if _goal26_tokens() >= GOAL26_TOKEN_BUDGET:
        return False, f"Goal #26 hard token budget reached ({_goal26_tokens()}/{GOAL26_TOKEN_BUDGET})"
    return True, "ok"


def ensure_repo(name, meta):
    dest = REPOS_DIR / name
    if (dest / ".git").exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_LFS_SKIP_SMUDGE="1")
    r = subprocess.run(
        ["git", "clone", "--depth", "1", "--filter=blob:none", "--quiet", meta["url"], str(dest)],
        capture_output=True, text=True, timeout=300, env=env,
    )
    if r.returncode != 0:
        say(f"clone FAILED {name}: {(r.stderr or '')[:160]}")
        return None
    return dest


BUILD_WORDS = ("build", "construct", "prune", "pack", "layout", "index", "insert")
QUERY_WORDS = ("search", "scan", "query", "walk", "traverse")


def _file_score(path: Path, rel: str):
    name_l = rel.lower()
    if any(f"/{d}/" in f"/{name_l}" for d in SKIP_DIRS):
        return -1
    # 2026-12-14 Upgrade 3: skip Python/pybind wrapper files — they are not engine kernels
    if "/python/" in f"/{name_l}" or "binding" in name_l or "pybind" in name_l:
        return -1
    try:
        if path.stat().st_size > 400_000:
            return -1
        head = path.read_text(encoding="utf-8", errors="ignore")[:12_000].lower()
    except Exception:
        return -1
    return sum(head.count(w) + 3 * name_l.count(w) for w in HOT_WORDS)


def _paired_excerpt(repo: Path, p: Path, all_scored):
    """Upgrade 3 (pair-aware chunking): if reading a build/write-side file, attach the
    matching query/read-side consumer from the same module (and vice versa) so the
    writer/reader invariants are visible in one prompt."""
    name_l = p.name.lower()
    is_build = any(w in name_l for w in BUILD_WORDS)
    is_query = any(w in name_l for w in QUERY_WORDS)
    if not (is_build or is_query):
        return ""
    want = QUERY_WORDS if is_build else BUILD_WORDS
    same_dir = [c for _, c, _ in all_scored if c.parent == p.parent and c != p
                and any(w in c.name.lower() for w in want)]
    if not same_dir:
        same_dir = [c for _, c, _ in all_scored if c != p
                    and any(w in c.name.lower() for w in want)
                    and c.parent.parent == p.parent.parent]
    if not same_dir:
        return ""
    q = same_dir[0]
    try:
        qtxt = q.read_text(encoding="utf-8", errors="ignore")[:9_000]
    except Exception:
        return ""
    role = "QUERY-SIDE READER" if is_build else "BUILD-SIDE WRITER"
    return f"\n\n=== PAIRED {role} (writer/reader invariant context): {q.relative_to(repo)} ===\n{qtxt}"


def _split_lines(text: str, max_chars: int):
    lines = text.splitlines()
    buf, start, cur = [], 1, 0
    for idx, line in enumerate(lines, 1):
        buf.append(line)
        cur += len(line) + 1
        if cur >= max_chars:
            yield start, idx, "\n".join(buf)
            buf, start, cur = [], idx + 1, 0
    if buf:
        yield start, len(lines), "\n".join(buf)


def iter_repo_chunks(name, meta):
    repo = ensure_repo(name, meta)
    if not repo:
        return
    scored = []
    for p in repo.rglob("*"):
        if not p.is_file():
            continue
        if p.suffix.lower() not in SRC_EXT and not p.name.upper().startswith("README"):
            continue
        rel = str(p.relative_to(repo))
        sc = _file_score(p, rel)
        if sc > 0:
            scored.append((sc, p, rel))
    scored.sort(key=lambda x: -x[0])
    for _, p, rel in scored[:MAX_FILES_PER_RIVAL]:
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except Exception:
            continue
        paired = _paired_excerpt(repo, p, scored)
        for s, e, chunk in _split_lines(txt, CHUNK_CHARS - len(paired)):
            cid = hashlib.sha1(f"repo:{name}:{rel}:{s}:{chunk[:200]}".encode()).hexdigest()[:16]
            ref = f"{name}:{rel}:L{s}-L{e}"
            header = f"PUBLIC RIVAL SOURCE | repo={meta['url']} | license={meta['license']} | file={ref}\n\n"
            yield cid, ref, header + chunk + paired


def iter_pdf_chunks():
    if not PAPERS_DIR.exists():
        return
    for pdf in sorted(PAPERS_DIR.glob("*.pdf")):
        try:
            r = subprocess.run(["pdftotext", "-layout", str(pdf), "-"],
                               capture_output=True, text=True, timeout=90)
            txt = r.stdout or ""
        except Exception:
            continue
        m = re.search(r"\n\s*(?:References|REFERENCES)\s*\n", txt)
        if m and m.start() > len(txt) * 0.3:
            txt = txt[:m.start()]
        if len(txt) < 2000:
            continue
        max_pdf_chunks = int(os.environ.get("YP_RIVAL_MAX_PDF_CHUNKS", "40"))
        for i, (s, e, chunk) in enumerate(_split_lines(txt, CHUNK_CHARS)):
            if i >= max_pdf_chunks:  # 2026-12-14: full paper + appendix (was 8)
                break
            cid = hashlib.sha1(f"pdf:{pdf.name}:{i}:{chunk[:200]}".encode()).hexdigest()[:16]
            ref = f"paper:{pdf.stem}:chunk{i+1}"
            header = f"PUBLIC RIVAL PAPER | file={pdf.name} | section≈lines {s}-{e}\n\n"
            yield cid, ref, header + chunk


def parse_cards(raw: str):
    s = raw.strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
    a, b = s.find("["), s.rfind("]")
    if a < 0 or b <= a:
        return []
    try:
        arr = json.loads(s[a:b + 1])
        return [x for x in arr if isinstance(x, dict) and x.get("name") and x.get("mechanism")]
    except Exception:
        return []


def write_card(rival, card, verdict, reason):
    slug = re.sub(r"[^a-z0-9]+", "_", str(card.get("name", "mechanism")).lower()).strip("_")[:55] or "mechanism"
    base = f"{rival}__{slug}"
    rec = dict(card)
    rec.update({"rival": rival, "verdict": verdict, "verdict_reason": reason,
                "extracted_at": time.strftime("%Y-%m-%dT%H:%M:%S")})
    path = CARDS_DIR / f"{base}.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old.get("mechanism") == rec.get("mechanism"):
            return False
        path = CARDS_DIR / f"{base}_{int(time.time()) % 100000}.json"
    path.write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    eff = rec.get("expected_effect") or {}
    md = (
        f"# {rec.get('name')} ({rival})\n\n"
        f"- **Verdict:** `{verdict}` — {reason}\n"
        f"- **Source:** `{rec.get('source_ref', '?')}` · License: `{rec.get('license', '?')}`\n"
        f"- **Target Rust file:** `{rec.get('target_rust_file', '?')}` · Risk: `{rec.get('risk', '?')}`\n"
        f"- **Expected effect (UNVERIFIED):** QPS: {eff.get('qps', '?')} · Recall: {eff.get('recall', '?')} · RAM: {eff.get('ram', '?')}\n\n"
        f"## Mechanism\n{rec.get('mechanism', '')}\n\n"
        f"## Invariants\n{rec.get('invariants', '')}\n\n"
        f"## Rust implementation sketch\n{rec.get('impl_sketch', '')}\n"
    )
    path.with_suffix(".md").write_text(md)
    return True


def write_report(st):
    cards = []
    for p in sorted(CARDS_DIR.glob("*.json")):
        c = json.loads(p.read_text())
        ref_l = str(c.get("source_ref", "")).lower()
        if "/python/" in ref_l or "bindings." in ref_l:
            continue  # Upgrade 3: exclude wrapper-only cards from final report
        cards.append(c)
    rank_risk = {"low": 0, "medium": 1, "high": 2}
    groups = {"NEW-CANDIDATE": [], "BANKED": [], "KILLED-DO-NOT-RETRY": []}
    for c in cards:
        groups.setdefault(c.get("verdict", "NEW-CANDIDATE"), []).append(c)
    groups["NEW-CANDIDATE"].sort(key=lambda c: rank_risk.get(str(c.get("risk", "high")).lower(), 3))
    lines = [
        "# Goal #26 — Rival Code & Paper Mechanism Study",
        f"*Generated {time.strftime('%Y-%m-%d %H:%M:%S')} · {len(cards)} cited cards "
        f"({len(groups['NEW-CANDIDATE'])} new candidates, {len(groups['BANKED'])} already banked, "
        f"{len(groups['KILLED-DO-NOT-RETRY'])} killed/do-not-retry)*",
        "",
        "**Basis:** static reading of public rival repos + papers only; no rival code executed. "
        "All expected gains are **UNVERIFIED-ESTIMATE** until tested in the Rust sandbox.",
        "",
        "## 1. Ranked NEW-CANDIDATE upgrades",
        "| # | Mechanism | Rival | Target Rust file | Risk | Source |",
        "|---:|---|---|---|---|---|",
    ]
    for i, c in enumerate(groups["NEW-CANDIDATE"], 1):
        lines.append(f"| {i} | **{c.get('name')}** | {c.get('rival')} | `{c.get('target_rust_file')}` | {c.get('risk')} | `{c.get('source_ref')}` |")
    for i, c in enumerate(groups["NEW-CANDIDATE"], 1):
        eff = c.get("expected_effect") or {}
        lines += [
            "", f"### {i}. {c.get('name')} ({c.get('rival')})",
            f"- **Source:** `{c.get('source_ref')}` · License: `{c.get('license')}` · Risk: `{c.get('risk')}`",
            f"- **Expected (UNVERIFIED):** QPS {eff.get('qps', '?')} · Recall {eff.get('recall', '?')} · RAM {eff.get('ram', '?')}",
            f"- **Mechanism:** {c.get('mechanism')}",
            f"- **Invariants:** {c.get('invariants')}",
            f"- **Rust sketch:** {c.get('impl_sketch')}",
        ]
    for key, title in (("BANKED", "Already banked in Yellow (do not duplicate)"),
                       ("KILLED-DO-NOT-RETRY", "Killed / parity in Yellow graveyard (do not retry)")):
        lines += ["", f"## {title}", "| Mechanism | Rival | Source | Reason |", "|---|---|---|---|"]
        for c in groups.get(key, []):
            lines.append(f"| {c.get('name')} | {c.get('rival')} | `{c.get('source_ref')}` | {c.get('verdict_reason')} |")
    REPORT_FILE.write_text("\n".join(lines) + "\n")
    return len(cards), len(groups["NEW-CANDIDATE"])


def mark_goal_completed():
    if not GOALS_FILE.exists():
        return
    rows = [json.loads(l) for l in GOALS_FILE.read_text().splitlines() if l.strip()]
    for r in rows:
        if r.get("domain") == "engine_speed" and r.get("source") == "user":
            r["status"] = "completed"
            r["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    GOALS_FILE.write_text("".join(json.dumps(r) + "\n" for r in rows))


def main():
    ok, why = guard_ok()
    if not ok:
        say(f"idle: {why}")
        return
    CARDS_DIR.mkdir(parents=True, exist_ok=True)
    st = load_state()
    if st.get("goal26_completed"):
        say("Goal #26 already completed — nothing owed")
        return
    processed = st["processed"]
    budget = MAX_CHUNKS_PER_RUN
    total_new = 0

    sources = []
    for name, meta in RIVALS.items():
        if not st["repos"].get(name, {}).get("done"):
            sources.append(("repo", name, meta))
    sources.append(("pdf", "rival_papers", {}))

    for kind, name, meta in sources:
        if budget <= 0:
            break
        gen = iter_repo_chunks(name, meta) if kind == "repo" else iter_pdf_chunks()
        seen_this_source = 0
        for cid, ref, payload in gen:
            seen_this_source += 1
            if cid in processed:
                continue
            if budget <= 0:
                break
            ok, why = guard_ok()
            if not ok:
                say(f"pausing mid-run: {why}")
                save_state(st)
                return
            try:
                raw = lc.consult("mechanism_extract", payload)
                cards = parse_cards(raw)
            except SystemExit as e:
                say(f"token ceiling: {e}")
                save_state(st)
                return
            except ValueError as e:
                say(f"chunk REFUSED by privacy/cost gate ({ref}): {e}")
                processed[cid] = "refused"
                save_state(st)
                continue
            except Exception as e:
                say(f"chunk ERROR ({ref}): {e}")
                processed[cid] = "error"
                save_state(st)
                continue
            n_new = 0
            for card in cards:
                verdict, reason = classify_card(card)
                if write_card(name, card, verdict, reason):
                    n_new += 1
                    if verdict == "NEW-CANDIDATE":
                        total_new += 1
            processed[cid] = f"ok:{len(cards)}"
            budget -= 1
            save_state(st)
            say(f"{ref}: extracted {len(cards)} cards ({n_new} new)")
        if seen_this_source > 0 and kind == "repo":
            st["repos"].setdefault(name, {})["done"] = True
            save_state(st)

    n_cards, n_cand = write_report(st)
    all_repos_done = all(st["repos"].get(r, {}).get("done") for r in RIVALS)
    if all_repos_done and budget > 0:
        st["goal26_completed"] = True
        save_state(st)
        try:
            from scripts import rival_judge
            rival_judge.run_judge()
        except Exception as e:
            say(f"judge pass error (non-fatal): {e}")
        mark_goal_completed()
        REPORT_COPY.parent.mkdir(parents=True, exist_ok=True)
        REPORT_COPY.write_text(REPORT_FILE.read_text())
        subprocess.run(["/root/yp_notify.sh",
                        f"GOAL #26 COMPLETE — {n_cand} new rival mechanism candidates",
                        f"{n_cards} cited cards extracted. Report: {REPORT_COPY}"],
                       capture_output=True, timeout=60)
        say(f"GOAL #26 COMPLETE: {n_cards} cards ({n_cand} new candidates) → {REPORT_COPY}")
    else:
        say(f"beat done: {n_cards} cards so far ({n_cand} new candidates); continuing next beat")


if __name__ == "__main__":
    main()
