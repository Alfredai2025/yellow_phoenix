#!/usr/bin/env python3
"""rust_sandbox.py — Upgrade 1 driver (2026-12-14).

Takes ONE rival Mechanism Card (or --baseline-check for an unmodified copy),
drafts a candidate Rust patch via llm_consult('rust_patch'), applies it ONLY
inside a tempdir sandbox copy, runs cargo test + build + A/B recall/QPS/RAM
benchmark, and writes a measured report + .patch.

HARD BOUNDARIES (user law 2026-12-13):
  - NEVER modifies /root/yellow_phoenix/src/ or its live target/ binary.
  - NEVER promotes (no SelfModificationSandbox.propose call exists here).
  - NEVER uploads or pushes anywhere.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))
from yp_autonomic import llm_consult as lc  # noqa: E402
from yp_autonomic.evolution.rust_testbed import (  # noqa: E402
    ALLOWED_FILES, RESULTS_DIR, SANDBOX_TARGET, RustSandboxTestbed,
)

# Piece 1 (2026-12-14, from cgt_v2/auto_codegen.py): pre-compile Rust safety screen.
# Existing engine files already contain SIMD `unsafe` blocks (19 in glove_engine, 22 in glove2_kernel),
# so we ban NEW `unsafe` blocks and compare host/IO/FFI construct counts against the original file.
RUST_FORBIDDEN_RE = re.compile(
    r"(\bunsafe\b|std::process|std::fs|std::net|include_str!|include_bytes!|include!"
    r"|macro_rules!|extern\s+\"C\"|dlopen|Command::)")


def safety_screen_rust(code: str, orig: str = ""):
    for m in RUST_FORBIDDEN_RE.finditer(code):
        tok = m.group(0)
        if tok == "unsafe":
            if code.count("unsafe") > orig.count("unsafe"):
                return False, "patch adds a NEW `unsafe` block (not allowed)"
        elif code.count(tok) > orig.count(tok):
            return False, f"patch adds forbidden Rust construct: {tok!r}"
    return True, "ok"


def check_test_integrity(orig: str, new_code: str):
    """Piece 3 anti-cheat: never let a candidate delete/rename existing #[test] fns or add #[ignore]."""
    orig_tests = set(re.findall(r"#\[test\]\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)", orig))
    new_tests = set(re.findall(r"#\[test\]\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)", new_code))
    missing = orig_tests - new_tests
    if missing:
        return False, f"patch deletes/renames existing tests: {sorted(missing)}"
    if new_code.count("#[ignore") > orig.count("#[ignore"):
        return False, "patch adds #[ignore] to skip tests"
    return True, "ok"


def _apply_diff(rel: str, base_code: str, diff: str):
    with tempfile.TemporaryDirectory(prefix="yp_diff_check_") as td:
        tp = Path(td) / rel
        tp.parent.mkdir(parents=True, exist_ok=True)
        tp.write_text(base_code)
        r = subprocess.run(["patch", "-p1", "--fuzz=3", "--no-backup-if-mismatch", "-s"], input=diff,
                           cwd=td, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            r = subprocess.run(["git", "apply", "--recount", "-C1", "--whitespace=nowarn", "-"], input=diff,
                               cwd=td, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None, f"diff did not apply cleanly: {(r.stderr or '')[:300]}"
        return tp.read_text(encoding="utf-8"), "ok"


def ask_llm_to_fix_rust(rel: str, code: str, err: str, card: dict) -> str:
    """cgt_v2 ask_llm_to_fix pattern: feed compiler diagnostics back for a corrective diff."""
    payload = (
        f"Your previous Rust patch to {rel} failed `cargo check`. Fix ONLY the compile errors.\n"
        f"Mechanism goal: {card.get('name')} — {str(card.get('mechanism', ''))[:400]}\n"
        f"COMPILER DIAGNOSTICS (tail):\n{err[-3500:]}\n\n"
        f"CURRENT BROKEN FILE EXCERPT ({rel}):\n{_excerpt_for_card(code, card)}\n\n"
        f"Output ONLY a unified diff (--- a/{rel} / +++ b/{rel}) against the CURRENT BROKEN FILE above, "
        f"using 3 lines of EXACT VERBATIM context (never include [LINES ...] markers). "
        f"Keep it SMALL (<120 changed lines). No new unsafe, no std::process/fs/net, preserve all existing #[test] functions."
    )
    raw = lc.consult("rust_patch", payload)
    if raw.strip().startswith("CANNOT_PORT"):
        return ""
    return extract_diff(raw)


def compile_with_retries(rel: str, files: dict, card: dict, max_fixes: int = 3):
    """Piece 1: fast `cargo check` gate with up to 3 LLM compile-fix retries in an isolated tempdir."""
    orig = (ROOT / rel).read_text(encoding="utf-8")
    code = files[rel]
    env = dict(os.environ)
    env["PATH"] = "/root/.cargo/bin:" + env.get("PATH", "")
    env["CARGO_TARGET_DIR"] = str(SANDBOX_TARGET)
    env["CARGO_NET_OFFLINE"] = "true"
    env["CARGO_INCREMENTAL"] = "0"
    tb = RustSandboxTestbed()
    with tempfile.TemporaryDirectory(prefix="yp_rust_fix_") as sdir:
        sp = Path(sdir)
        for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
            if (ROOT / item).exists():
                import shutil
                shutil.copy2(ROOT / item, sp / item)
        import shutil
        shutil.copytree(ROOT / "src", sp / "src", ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))
        for sub in ("benches", "examples"):
            if (ROOT / sub).is_dir():
                shutil.copytree(ROOT / sub, sp / sub)
        (sp / rel).write_text(code)
        last_err = ""
        for attempt in range(max_fixes + 1):
            rc, out, err = tb._spawn(["cargo", "check", "--release", "--bin", "glove_engine"],
                                     cwd=sdir, env=env, timeout=300)
            if rc == 0:
                return {rel: code}, f"ok (compile attempts={attempts_str(attempt)})", attempt
            last_err = (err + "\n" + out)[-3500:]
            if attempt >= max_fixes:
                break
            diff = ask_llm_to_fix_rust(rel, code, last_err, card)
            if not diff:
                break
            new_code, why = _apply_diff(rel, code, diff)
            if new_code is None:
                last_err = why
                break
            ok_s, why_s = safety_screen_rust(new_code, orig)
            ok_t, why_t = check_test_integrity(orig, new_code)
            if not (ok_s and ok_t):
                last_err = why_s if not ok_s else why_t
                break
            code = new_code
            (sp / rel).write_text(code)
        return None, f"compile failed after {attempt + 1} attempt(s): {last_err[-400:]}", attempt + 1


def attempts_str(n):
    return str(n + 1)


def extract_diff(raw: str) -> str:
    s = raw.strip()
    if s.startswith("CANNOT_PORT"):
        return s
    s = re.sub(r"^```(?:diff|patch)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
    i = s.find("--- a/")
    if i < 0:
        i = s.find("diff --git")
    return s[i:].strip() + "\n" if i >= 0 else ""


def _top_level_blocks(orig: str):
    starts = [m.start() for m in re.finditer(r"(?m)^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|impl|fn|unsafe\s+fn|const|static)\b", orig)]
    return [(s, starts[i + 1] if i + 1 < len(starts) else len(orig), orig[s:starts[i + 1] if i + 1 < len(starts) else len(orig)])
            for i, s in enumerate(starts)]


def _excerpt_for_card(orig: str, card: dict, budget: int = 42_000, extra_fn: str = "") -> str:
    """Pack imports + top-level Rust items most relevant to the card within budget.
    Markers live OUTSIDE the code blocks so the model never copies them into diff context."""
    total_lines = orig.count("\n") + 1
    if len(orig) <= budget and not extra_fn:
        return f"File {total_lines} lines (COMPLETE FILE):\n" + orig
    head = orig[:2200]
    blocks = [b for b in _top_level_blocks(orig) if b[0] >= 2200]
    kws = set(re.findall(r"[a-zA-Z_]{4,}", (str(card.get("name", "")) + " " + str(card.get("mechanism", ""))).lower()))
    if extra_fn:
        kws.add(extra_fn.lower())
    must = ("greedy_dyn", "greedy2c", "Walker", "Visited", "DynKernel", "Heap4", "load_engine")
    def score(b):
        txt = b[2].lower()
        return (1000 if extra_fn and extra_fn.lower() in txt[:200] else 0) + sum(txt.count(k) for k in kws) + 50 * sum(m in b[2] for m in must)
    ranked = sorted(blocks, key=score, reverse=True)
    chosen, used = [], len(head)
    for b in ranked:
        if used + len(b[2]) + 60 > budget:
            continue
        chosen.append(b)
        used += len(b[2]) + 60
    chosen.sort(key=lambda b: b[0])
    parts = [f"File has {total_lines} lines (VERBATIM LINE RANGES below; omitted regions between ranges).\n"
             f"[LINES 1-{head.count(chr(10))}]\n" + head]
    for s, e, t in chosen:
        l1 = orig[:s].count("\n") + 1
        l2 = orig[:e].count("\n")
        parts.append(f"[LINES {l1}-{l2}]\n" + t)
    return "\n".join(parts)


def draft_patch(card: dict):
    rel = str(card.get("target_rust_file") or "")
    if rel not in ALLOWED_FILES:
        return None, f"target_rust_file {rel!r} not in sandbox allowlist {sorted(ALLOWED_FILES)}"
    orig = (ROOT / rel).read_text(encoding="utf-8")
    brief = {
        "name": card.get("name"), "rival": card.get("rival"),
        "source_ref": card.get("source_ref"), "mechanism": str(card.get("mechanism", ""))[:700],
        "invariants": str(card.get("invariants", ""))[:350],
        "impl_sketch": str(card.get("impl_sketch", ""))[:500],
        "target_rust_file": rel,
    }
    rules = (
        f"\n\nDIFF RULES: Output ONLY a unified diff (--- a/{rel} / +++ b/{rel}) with 3 lines of "
        f"EXACT VERBATIM context copied from the ranges above. NEVER include [LINES ...] markers in the diff. "
        f"Keep the diff SMALL (<120 changed lines). If the function you must edit is NOT shown above, "
        f"output exactly: NEED_CONTEXT: <exact_function_name>."
    )
    raw = ""
    for extra_fn in ("", "__retry__"):
        payload = (
            "MECHANISM CARD (public rival research):\n" + json.dumps(brief, ensure_ascii=False)
            + rules + f"\n\nCURRENT SANDBOX TARGET FILE ({rel}):\n"
            + _excerpt_for_card(orig, card, extra_fn=(extra_fn if extra_fn != "__retry__" else need_fn))
        )
        raw = lc.consult("rust_patch", payload)
        need = re.match(r"\s*NEED_CONTEXT:\s*([A-Za-z0-9_]+)", raw)
        if need and extra_fn == "":
            need_fn = need.group(1)
            continue
        break
    if raw.strip().startswith("CANNOT_PORT"):
        return None, raw.strip()
    diff = extract_diff(raw)
    if not diff:
        return None, "LLM did not return a unified diff"
    new_code, why = _apply_diff(rel, orig, diff)
    if new_code is None:
        return None, why
    ok_s, why_s = safety_screen_rust(new_code, orig)
    if not ok_s:
        return None, f"safety screen refused: {why_s}"
    ok_t, why_t = check_test_integrity(orig, new_code)
    if not ok_t:
        return None, f"test-integrity guard refused: {why_t}"
    return {rel: new_code}, "ok"


def write_report(variant_id: str, card: dict, res: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# Rust Sandbox Result — {variant_id}",
        f"- **Card:** `{card.get('name')}` ({card.get('rival')}) · Source: `{card.get('source_ref')}`",
        f"- **Status / Verdict:** `{res.get('status')}` / **`{res.get('verdict', 'N/A')}`**",
        f"- **Basis:** isolated tempdir copy, dedicated CARGO_TARGET_DIR, offline cargo, "
        f"GloVe-200 calibration ({res.get('nq', 200)}q, ef={res.get('ef')}, 2 alternating pairs, 1 thread)",
    ]
    if res.get("status") == "completed":
        lines += [
            f"- **QPS:** baseline **{res['qps_base']}** → candidate **{res['qps_new']}** (**{res['speedup']}×**) on Xeon Silver 4216 VM",
            f"- **Recall@100:** baseline {res['recall_base']} → candidate {res['recall_new']}",
            f"- **Peak RSS:** baseline {res['rss_base_mb']} MB → candidate {res['rss_new_mb']} MB",
            f"- **Answer FNV:** baseline `{res['fnv_base']}` → candidate `{res['fnv_new']}`",
        ]
    else:
        lines.append(f"- **Detail:** `{res.get('error', res.get('stage', '?'))}`")
    lines += [
        "",
        "**PROMOTION:** NONE — live `/root/yellow_phoenix/src/` and `target/` untouched. "
        "Human decision required to apply any `.patch`.",
    ]
    out = RESULTS_DIR / f"{variant_id}.md"
    out.write_text("\n".join(lines) + "\n")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--card", help="path to data/rival_study/cards/<card>.json")
    ap.add_argument("--baseline-check", action="store_true",
                    help="verify unmodified engine compiles/tests/benches identically in sandbox")
    ap.add_argument("--ef", type=int, default=5120)
    ap.add_argument("--nq", type=int, default=200)
    ap.add_argument("--no-notify", action="store_true")
    args = ap.parse_args()

    tb = RustSandboxTestbed()
    if args.baseline_check:
        vid = f"baseline_check_{int(time.time())}"
        files = {"src/bin/glove_engine.rs": (ROOT / "src/bin/glove_engine.rs").read_text()}
        res = tb.run_variant(vid, files, ef=args.ef, nq=args.nq)
        rep = write_report(vid, {"name": "baseline_sanity_check", "rival": "self",
                                 "source_ref": "src/bin/glove_engine.rs"}, res)
        print(json.dumps(res, indent=1))
        print("REPORT:", rep)
        return

    if not args.card:
        ap.error("--card or --baseline-check required")
    card = json.loads(Path(args.card).read_text())
    vid = f"{re.sub(r'[^a-z0-9]+', '_', card.get('name', 'card').lower())[:40]}_{int(time.time())}"
    files, why = draft_patch(card)
    if files is None:
        res = {"status": "skipped", "stage": "draft", "error": why}
    else:
        rel = next(iter(files))
        checked, cwhy, attempts = compile_with_retries(rel, files, card)
        res["compile_attempts"] = attempts
        if checked is None:
            res = {"status": "failed", "stage": "compile_retries", "error": cwhy, "compile_attempts": attempts}
        else:
            res = tb.run_variant(vid, checked, ef=args.ef, nq=args.nq)
            res["compile_attempts"] = attempts
    rep = write_report(vid, card, res)
    if not args.no_notify:
        subprocess.run(["/root/yp_notify.sh",
                        f"Rust sandbox {res.get('verdict', res.get('status'))}: {card.get('name')}",
                        f"{rep} | speedup={res.get('speedup')} recall={res.get('recall_new')}"],
                       capture_output=True, timeout=60)
    print(json.dumps(res, indent=1))
    print("REPORT:", rep)


if __name__ == "__main__":
    main()
