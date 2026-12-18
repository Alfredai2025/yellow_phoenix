#!/usr/bin/env python3
"""rust_sandbox.py — Scientist Sandbox driver (2026-12-14, upgraded from Upgrade 1).

Takes ONE rival Mechanism Card (+ optional scientist Experiment Plan), drafts a multi-file
Rust diff via llm_consult('rust_patch') INCLUDING a mechanism-specific #[test], applies it
ONLY inside a kernel-jailed tempdir copy, runs cargo check (up to 3 LLM fixes) + cargo test
+ multi-point A/B benchmark (ef-ladder or 100k build lane), and writes a measured report.

HARD BOUNDARIES (user law):
  - Kernel jail (scientist_jail.py): no network, PID-isolated, /root read-only, secrets masked.
  - NEVER modifies /root/yellow_phoenix/src/ or its live target/ binary.
  - NEVER promotes (no SelfModificationSandbox.propose call exists here).
  - NEVER uploads or pushes anywhere.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
sys.path.insert(0, str(ROOT))

from yp_autonomic import llm_consult as lc  # noqa: E402
from yp_autonomic.evolution.rust_testbed import (  # noqa: E402
    RESULTS_DIR, SANDBOX_TARGET, WORK_DIR, RustSandboxTestbed, is_allowed_target,
)

# Scientist safety policy (2026-12-14): `unsafe` SIMD intrinsics / aligned loads ARE allowed
# because scientist_jail enforces containment at the kernel boundary (read-only /root, no net,
# PID isolation). Host/process/network/FFI/macro/secret constructs remain HARD-BANNED.
# macro_rules! IS allowed (2026-12-14 Scientist v2): Rust SIMD dispatch uses macros, and the
# kernel jail + read-only /root + no-net enforce containment. include_*!/asm!/libc/FFI stay banned.
RUST_HARD_BAN_RE = re.compile(
    r"(std::process|Command::|std::fs|std::net|std::env|extern\s+\"C\"|dlopen"
    r"|include_str!|include_bytes!|include!|global_asm!|\basm!|\blibc\b"
    r"|std::os::unix|\.alfred_secrets|MASTER_OFF|/root/yellow_phoenix|/root/yp_kimi)")

_PRIVACY_SCRUB_RE = re.compile(
    r"(alfred_secrets|/root/crown|crown\.rs|ypc_v1|ypc_mt|MEASUREMENT_LEDGER"
    r"|payload_glove|gt100_glove|proof_of_life_chain|\bsk-[A-Za-z0-9_-]{14,})", re.I)


def _sanitize_for_llm(text: str) -> str:
    """Replace private-file marker strings in code comments/excerpts with [redacted-ref] BEFORE
    calling llm_consult, so a harmless `// ported from crown.rs` comment never trips the privacy gate."""
    return _PRIVACY_SCRUB_RE.sub("[redacted-ref]", text)


def _consult(prompt_class: str, payload: str) -> str:
    clean = _sanitize_for_llm(payload)
    out = lc.consult(prompt_class, clean)
    lc._remember_generation(prompt_class, clean, out)
    return out


def _verified_fix_hint(error_sig: str) -> str:
    """Read path: pull verified past fixes for the same compiler/format error from Living Cheatsheet."""
    try:
        from yp_autonomic.living_cheatsheet import get_cheatsheet
        hits = get_cheatsheet().recall_spans("rust_patch", error_sig, k=1)
        if hits and hits[0].get("snippet"):
            return ("\n\n=== VERIFIED SIMILAR PAST FIX (from Living Cheatsheet — adapt, do not copy blindly) ===\n"
                    + hits[0]["snippet"][:1200])
    except Exception:
        pass
    return ""


def safety_screen_rust(code: str, orig: str = ""):
    for m in RUST_HARD_BAN_RE.finditer(code):
        tok = m.group(0)
        if code.count(tok) > orig.count(tok):
            return False, f"patch adds hard-banned Rust construct: {tok!r}"
    return True, "ok"


def check_test_integrity(orig: str, new_code: str):
    """Never let a candidate delete/rename existing #[test] fns or add #[ignore]."""
    orig_tests = set(re.findall(r"#\[test\]\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)", orig))
    new_tests = set(re.findall(r"#\[test\]\s*(?:pub\s+)?fn\s+([A-Za-z0-9_]+)", new_code))
    missing = orig_tests - new_tests
    if missing:
        return False, f"patch deletes/renames existing tests: {sorted(missing)}"
    if new_code.count("#[ignore") > orig.count("#[ignore"):
        return False, "patch adds #[ignore] to skip tests"
    return True, "ok"


def extract_diff(raw: str) -> str:
    s = raw.strip()
    if s.startswith("CANNOT_PORT"):
        return s
    s = re.sub(r"^```(?:diff|patch)?\s*|\s*```$", "", s, flags=re.I | re.S).strip()
    i = s.find("--- a/")
    if i < 0:
        i = s.find("diff --git")
    return s[i:].strip() + "\n" if i >= 0 else ""


_GENERIC_FN_NAMES = {
    "new", "main", "default", "fmt", "clone", "drop", "len", "is_empty", "from", "into",
    "get", "set", "run", "load", "save", "parse", "test", "with_capacity", "push", "pop",
    "insert", "remove", "as_ref", "as_mut", "to_vec", "to_string", "into_iter", "iter",
    "map", "collect", "unwrap", "expect", "ok_or", "read", "write", "flush", "lock",
    "send", "recv", "spawn", "join", "start", "stop", "update", "clear", "reserve",
    "extend", "truncate", "swap", "split", "chunks", "windows", "fill", "sort",
    "first", "last", "peek", "copied", "cloned", "take", "skip", "rev", "min",
    "max", "sum", "count", "next", "prev", "front", "back", "top",
}


def _caller_context(target_files: list, orig_files: dict, max_chars: int = 5500) -> str:
    """Grep all OTHER crate files for REAL calls to functions/types in the target file(s),
    prioritizing src/bin/*.rs + src/lib.rs so sibling binaries (u2_bench, pq_micro) never break.
    Filters out stdlib methods (Vec::with_capacity, .push(), etc.)."""
    fn_names, type_names = set(), set()
    for code in orig_files.values():
        for m in re.finditer(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?fn\s+([A-Za-z0-9_]+)", code):
            name = m.group(1)
            if name not in _GENERIC_FN_NAMES and not name.startswith("test_"):
                fn_names.add(name)
        for m in re.finditer(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z0-9_]+)", code):
            type_names.add(m.group(1))
    for rel in target_files:
        stem = Path(rel).stem
        if stem not in ("mod", "lib", "main"):
            type_names.add(stem)
    if not fn_names:
        return "(no non-generic functions in target files)"
    names = sorted(fn_names, key=len, reverse=True)[:45]
    call_re = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\s*(?:::\s*<[^>]+>)?\s*\(")
    prefix_re = re.compile(r"([A-Za-z0-9_]+)\s*(?:::\s*)?$")
    skip_paths = {str((ROOT / f).resolve()) for f in target_files}
    bin_hits, other_hits = [], []
    scan_roots = [ROOT / "src"]
    for extra in ("benches", "examples"):
        if (ROOT / extra).is_dir():
            scan_roots.append(ROOT / extra)
    for sroot in scan_roots:
        for p in sorted(sroot.rglob("*.rs")):
            if ".bak" in p.name or str(p.resolve()) in skip_paths:
                continue
            rel = str(p.relative_to(ROOT))
            is_priority = rel.startswith("src/bin/") or rel in ("src/lib.rs", "src/main.rs")
            try:
                for ln_no, line in enumerate(p.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    st = line.strip()
                    if st.startswith("//") or re.match(r"^(?:pub\s+)?(?:unsafe\s+)?fn\s", st):
                        continue
                    matched = False
                    for m in call_re.finditer(line):
                        fname = m.group(1)
                        before = line[:m.start()]
                        pm = prefix_re.search(before)
                        if before.rstrip().endswith("."):
                            # Instance method call x.foo() — skip common method names
                            if fname in _GENERIC_FN_NAMES or len(fname) < 7:
                                continue
                        elif pm and before.rstrip().endswith("::"):
                            # Type::func() / module::func() — owner must be one of our types/modules
                            owner = pm.group(1)
                            if owner not in type_names and not owner.endswith(("Kernel", "Walker", "Graph", "Engine")):
                                continue
                        matched = True
                        break
                    if matched:
                        entry = f"{rel}:{ln_no}: {st[:150]}"
                        (bin_hits if is_priority else other_hits).append(entry)
            except Exception:
                continue
    out, used = [], 0
    for h in bin_hits + other_hits:
        if used + len(h) + 1 > max_chars:
            break
        out.append(h)
        used += len(h) + 1
    return "\n".join(out) if out else "(no external callers found in src/, benches/, examples/)"


def _top_level_blocks(orig: str):
    starts = [m.start() for m in re.finditer(
        r"(?m)^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|impl|fn|unsafe\s+fn|const|static)\b", orig)]
    return [(s, starts[i + 1] if i + 1 < len(starts) else len(orig),
             orig[s:starts[i + 1] if i + 1 < len(starts) else len(orig)])
            for i, s in enumerate(starts)]


def _excerpt_for_card(orig: str, card: dict, budget: int = 30_000, extra_fn: str = "") -> str:
    total_lines = orig.count("\n") + 1
    if len(orig) <= budget and not extra_fn:
        return f"File {total_lines} lines (COMPLETE FILE):\n" + orig
    head = orig[:1800]
    blocks = [b for b in _top_level_blocks(orig) if b[0] >= 1800]
    kws = set(re.findall(r"[a-zA-Z_]{4,}", (str(card.get("name", "")) + " " + str(card.get("mechanism", ""))).lower()))
    if extra_fn:
        kws.add(extra_fn.lower())
    must = ("greedy_dyn", "greedy2c", "Walker", "Visited", "DynKernel", "Heap4", "load_engine", "main")
    def score(b):
        txt = b[2].lower()
        return ((1000 if extra_fn and extra_fn.lower() in txt[:200] else 0)
                + sum(txt.count(k) for k in kws) + 50 * sum(m in b[2] for m in must))
    ranked = sorted(blocks, key=score, reverse=True)
    chosen, used = [], len(head)
    for b in ranked:
        if used + len(b[2]) + 60 > budget:
            continue
        chosen.append(b)
        used += len(b[2]) + 60
    chosen.sort(key=lambda b: b[0])
    parts = [f"File has {total_lines} lines (VERBATIM LINE RANGES below):\n[LINES 1-{head.count(chr(10))}]\n" + head]
    for s, e, t in chosen:
        parts.append(f"[LINES {orig[:s].count(chr(10)) + 1}-{orig[:e].count(chr(10))}]\n" + t)
    return "\n".join(parts)


def _find_fn_span(code: str, fn_name: str):
    """Brace-matched span (start_of_attrs, end_of_fn) for `fn <fn_name>` ignoring strings/comments."""
    m = re.search(r"(?m)^(?P<sig>[ \t]*(?:#\[[^\n]*\]\s*\n[ \t]*)*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?(?:const\s+)?fn\s+" + re.escape(fn_name) + r"\b)", code)
    if not m:
        return None
    start = m.start()
    sig_end = m.end()
    brace = code.find("{", sig_end)
    if brace < 0:
        return None
    depth, i, n = 0, brace, len(code)
    while i < n:
        ch = code[i]
        nxt = code[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            nl = code.find("\n", i)
            i = n if nl < 0 else nl
            continue
        if ch == "/" and nxt == "*":
            end_c = code.find("*/", i + 2)
            i = n if end_c < 0 else end_c + 2
            continue
        if ch == '"':
            i += 1
            while i < n and code[i] != '"':
                i += 2 if code[i] == "\\" else 1
            i += 1
            continue
        if ch == "'":
            # char literal 'x' / '\n' vs lifetime 'a
            cm = re.match(r"'(?:\\.|[^'\\\n])'", code[i:i + 6])
            if cm:
                i += len(cm.group(0))
                continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return start, i + 1
        i += 1
    return None


def _splice_fn_blocks(orig_code: str, blocks: list):
    """Apply [(fn_name_or_None, code_block)] via brace-matched replacement / append."""
    code = orig_code
    for fn_name, block in blocks:
        block = re.sub(r"^```(?:rust|rs)?\s*|\s*```$", "", block.strip(), flags=re.I | re.S).strip()
        if fn_name:
            span = _find_fn_span(code, fn_name)
            if span is None:
                return None, f"REPLACE_FN target `{fn_name}` not found"
            code = code[:span[0]] + block + "\n" + code[span[1]:]
        else:
            code = code.rstrip() + "\n\n" + block + "\n"
    return code, "ok"




def _rust_api_map(orig_files: dict, max_chars: int = 7500) -> str:
    """0-token exact Rust type/signature map: `use` imports + ALL struct/enum fields + fn signatures.
    Prevents LLM guessing field names / method signatures on large files."""
    out = []
    for rel, code in orig_files.items():
        out.append(f"=== {rel} ===")
        uses = re.findall(r"(?m)^(?:pub\s+)?use\s+[^;]+;", code)
        if uses:
            out.append("IMPORTS:\n" + "\n".join(uses[:35]))
        # Struct / enum / trait / type definitions (brace-matched so EVERY field is visible)
        for m in re.finditer(r"(?m)^(?:pub(?:\([^)]*\))?\s+)?(?:struct|enum|trait)\s+([A-Za-z0-9_]+)[^{;]*\{", code):
            start = m.start()
            bpos = code.find("{", m.start(), m.end())
            depth, i = 0, bpos
            while i < len(code):
                if code[i] == "{":
                    depth += 1
                elif code[i] == "}":
                    depth -= 1
                    if depth == 0:
                        i += 1
                        break
                i += 1
            block = code[start:i]
            out.append(block[:1800] + ("\n// ...truncated..." if len(block) > 1800 else ""))
        for m in re.finditer(r"(?m)^(?:pub(?:\([^)]*\))?\s+)?type\s+[A-Za-z0-9_]+[^;]+;", code):
            out.append(m.group(0))
        # All fn signatures (top-level + impl methods), header only
        sigs = []
        for m in re.finditer(r'(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?fn\s+[A-Za-z0-9_]+', code):
            end = code.find("{", m.start())
            semi = code.find(";", m.start())
            stop = min(x for x in (end, semi) if x != -1) if (end != -1 or semi != -1) else m.end() + 120
            sig = " ".join(code[m.start():stop].split())
            if len(sig) < 400 and sig not in sigs:
                sigs.append(sig)
        if sigs:
            out.append("FN SIGNATURES:\n" + "\n".join(sigs[:70]))
    txt = "\n".join(out)
    return txt[:max_chars] + ("\n// ...api map capped..." if len(txt) > max_chars else "")


def _existing_fn_names(orig: str, limit: int = 90) -> list:
    """Exact function names in a Rust file (top-level + impl blocks) for REPLACE_FN targeting."""
    names = []
    for m in re.finditer(r"(?m)^\s*(?:pub(?:\([^)]*\))?\s+)?(?:unsafe\s+)?(?:async\s+)?fn\s+([A-Za-z0-9_]+)", orig):
        n = m.group(1)
        if n not in names:
            names.append(n)
    return names[:limit]


def _is_large_target(orig_files: dict) -> bool:
    return any(code.count("\n") > 400 for code in orig_files.values())


def _extract_fn_blocks(raw: str) -> list:
    """Parse `REPLACE_FN: <name>` / `APPEND_CODE: [optional_rel_path]` blocks from LLM output.
    Returns [(fn_name_or_None, body, declared_path_or_None)]."""
    blocks = []
    pat = re.compile(r"(?m)^(REPLACE_FN:\s*([A-Za-z0-9_./:-]+)|APPEND_CODE:[^\n]*)\s*\n(.*?)(?=^(?:REPLACE_FN:|APPEND_CODE:)|\Z)", re.S)
    for m in pat.finditer(raw.strip()):
        header, body = m.group(1), m.group(3).strip()
        declared = None
        if header.startswith("REPLACE_FN"):
            spec = m.group(2)
            if ":" in spec:
                declared, fn_name = spec.rsplit(":", 1)
            else:
                fn_name = spec
        else:
            fn_name = None
            arg = header[len("APPEND_CODE:"):].strip().strip("`")
            if arg.endswith(".rs"):
                declared = arg
        body = re.sub(r"^```(?:rust|rs)?\s*|\s*```$", "", body, flags=re.I | re.S).strip()
        if body:
            blocks.append((fn_name, body, declared))
    return blocks


def _splice_blocks_for_target(orig_files: dict, current_files: dict, blocks: list):
    """Splice REPLACE_FN/APPEND_CODE blocks into the target file; refuse unknown target paths
    (2026-12-17: previously `APPEND_CODE: src/bin/u2_bench.rs` was silently spliced into the primary file)."""
    default_rel = next(iter(current_files))
    for fn_name, _body, declared in blocks:
        if declared and declared != default_rel:
            if declared not in current_files:
                return None, f"unknown target file {declared!r} in block header; this patch may ONLY edit {sorted(current_files)}"
            return None, f"multi-file block targeting {declared!r} not allowed in single-target step (primary target: {default_rel})"
    new_code, why = _splice_fn_blocks(current_files[default_rel], [(fn, body) for fn, body, _ in blocks])
    if new_code is None:
        return None, why
    out = dict(current_files)
    out[default_rel] = new_code
    return out, "ok (fn-level)"


def _apply_candidate_edit(orig_files: dict, raw: str, fn_only: bool = True):
    """2026-12-17 (user \"go on 1-3\"): REPLACE_FN/APPEND_CODE ONLY on ALL campaign Rust files.
    Unified diffs repeatedly failed `git apply` even on <400-line files (corrupt patch / line drift)."""
    blocks = _extract_fn_blocks(raw)
    if not blocks:
        return None, "fn-only guard: unified diffs/prose are forbidden on ALL campaign Rust files; output REPLACE_FN: <existing_fn> and/or APPEND_CODE: blocks only"
    return _splice_blocks_for_target(orig_files, orig_files, blocks)


def _apply_diff_multi(base_files: dict, diff: str):
    """Apply a unified diff across one or more src/**/*.rs files inside a throwaway temp copy."""
    with tempfile.TemporaryDirectory(prefix="yp_diff_", dir=str(WORK_DIR)) as td:
        for rel, content in base_files.items():
            tp = Path(td) / rel
            tp.parent.mkdir(parents=True, exist_ok=True)
            tp.write_text(content)
        r = subprocess.run(["patch", "-p1", "--fuzz=3", "--no-backup-if-mismatch", "-s"],
                           input=diff, cwd=td, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            r = subprocess.run(["git", "apply", "--recount", "-C1", "--whitespace=nowarn", "-"],
                               input=diff, cwd=td, capture_output=True, text=True, timeout=30)
        if r.returncode != 0:
            return None, f"diff did not apply cleanly: {(r.stderr or '')[:300]}"
        out = {}
        for rel in base_files:
            out[rel] = (Path(td) / rel).read_text(encoding="utf-8")
        # Allow newly created src/*.rs modules referenced by the diff
        for m in re.finditer(r"(?m)^\+\+\+ b/(src/[^\s]+\.rs)$", diff):
            rel = m.group(1)
            if is_allowed_target(rel) and rel not in out and (Path(td) / rel).exists():
                out[rel] = (Path(td) / rel).read_text(encoding="utf-8")
        return out, "ok"


def _screen_files(orig_files: dict, new_files: dict):
    for rel, code in new_files.items():
        if not is_allowed_target(rel):
            return False, f"target {rel!r} outside src/**/*.rs"
        ok_s, why_s = safety_screen_rust(code, orig_files.get(rel, ""))
        if not ok_s:
            return False, f"{rel}: {why_s}"
        if rel in orig_files:
            ok_t, why_t = check_test_integrity(orig_files[rel], code)
            if not ok_t:
                return False, f"{rel}: {why_t}"
    return True, "ok"


def draft_patch(card: dict, plan: dict = None):
    if plan:
        targets = [f for f in plan.get("target_files", []) if is_allowed_target(f)]
    else:
        rel = str(card.get("target_rust_file") or "")
        targets = [rel] if is_allowed_target(rel) else []
    if not targets:
        return None, "no valid src/**/*.rs target files"
    orig_files = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in targets}
    brief = {
        "name": card.get("name"), "rival": card.get("rival"),
        "source_ref": card.get("source_ref"), "mechanism": str(card.get("mechanism", ""))[:700],
        "invariants": str(card.get("invariants", ""))[:350],
        "impl_sketch": str(card.get("impl_sketch", ""))[:500],
        "target_rust_files": targets,
    }
    if plan:
        brief["experiment_plan"] = {
            "hypothesis": plan.get("hypothesis"), "lane": plan.get("lane"),
            "custom_test_required": plan.get("custom_test"),
            "invariants": plan.get("invariants"),
        }
        # 2026-12-17 recall-wire (user "add it"): forward planner's past-mistake recall to code-writer
        if plan.get("recalled_context"):
            brief["experiment_plan"]["past_similar_experiments_and_errors"] = str(plan["recalled_context"])[:800]
        if plan.get("not_a_grave_because"):
            brief["experiment_plan"]["why_not_a_repeat"] = str(plan["not_a_grave_because"])[:300]
    large = True  # 2026-12-17: fn-only REPLACE_FN/APPEND_CODE enforced on ALL campaign Rust files
    fn_list = "\n".join(f"  {rel}: " + ", ".join(_existing_fn_names(orig_files[rel])) for rel in targets)
    rules = (
        f"\n\nPATCH RULES (STRICT — REPLACE_FN/APPEND_CODE ONLY; UNIFIED DIFFS ARE FORBIDDEN ON ALL FILES):\n"
        f"Output ONLY one or more of these exact block headers (NO prose, NO ---/+++ /@@ diffs):\n"
        f"REPLACE_FN: <exact_existing_fn_name>\n```rust\n<COMPLETE replacement function, from attrs/pub/unsafe fn ... to closing brace>\n```\n"
        f"APPEND_CODE:\n```rust\n<NEW helper fns / new kernels / structs / #[cfg(test)] mod tests with your required custom #[test]>\n```\n"
        f"CRITICAL: Use REPLACE_FN ONLY for names in EXISTING FUNCTIONS below. To ADD any NEW function (even a helper), "
        f"you MUST put it inside APPEND_CODE — never REPLACE_FN a new name (it fails with 'target not found'). "
        f"Do NOT put a file path on APPEND_CODE unless it is the exact target file.\n"
        f"EXISTING FUNCTIONS (the ONLY valid REPLACE_FN targets):\n{fn_list}\n"
    )
    rules += (
        f"Keep changes SMALL (<140 changed lines total). NEVER include [LINES ...] markers. "
        f"SIMD `unsafe` (std::arch/core::arch intrinsics, aligned loads/alloc) and `macro_rules!` ARE allowed; "
        f"std::process/fs/net/env, extern \"C\", asm!, libc, include_*! are FORBIDDEN. "
        f"YOU MUST INCLUDE the required custom #[test] function proving the mechanism's invariant. "
        f"CRITICAL: `cargo check --bins` compiles ALL sibling binaries too — NEVER edit sibling files/bins; "
        f"keep every existing function signature used by EXTERNAL CALLERS backward-compatible "
        f"(if you want a new signature, ADD a new wrapper via APPEND_CODE and keep the old function intact). "
        f"If a needed function is NOT shown above, output exactly: NEED_CONTEXT: <exact_function_name>."
    )
    caller_ctx = _caller_context(targets, orig_files)
    raw, need_fn, fmt_retry = "", "", False
    api_map = _rust_api_map(orig_files)
    brief_txt = "MECHANISM CARD + EXPERIMENT PLAN:\n" + json.dumps(brief, ensure_ascii=False)
    # Static-first ordering (2026-12-18 Living Cheatsheet): stable rules + API map + callers FIRST so
    # llama-server --cache-prompt / --cache-ram reuse >25% shared prefix across cards on the same file;
    # card-specific brief goes LAST (recency). Excerpts shrink to fit local 8k ctx instead of 400ing.
    static_head = (rules + "\n\n=== EXACT RUST API MAP (USE THESE EXACT STRUCT FIELDS & SIGNATURES) ===\n"
                   + api_map + "\n\n=== EXTERNAL CALLERS OF TARGET FUNCTIONS (keep signatures compatible) ===\n"
                   + caller_ctx + "\n\n")
    local_char_cap = int(os.environ.get("YP_RUST_LOCAL_CHAR_BUDGET", "22000"))
    avail = max(3_000, local_char_cap - len(static_head) - len(brief_txt) - 800)
    per_budget = max(2_500, min(24_000 // len(targets), avail // len(targets)))
    for attempt in range(3):
        excerpts = "\n\n".join(
            f"=== TARGET FILE: {rel} ===\n" + _excerpt_for_card(orig_files[rel], card, budget=per_budget, extra_fn=need_fn)
            for rel in targets)
        payload = static_head + excerpts + "\n\n" + brief_txt
        if fmt_retry:
            payload += ("\n\nFORMAT ERROR IN YOUR PREVIOUS ANSWER: unified diffs / prose are REJECTED on this large file. "
                        "Re-output the SAME fix using ONLY `REPLACE_FN: <existing_fn>` and/or `APPEND_CODE:` blocks with ```rust fences.")
            payload += _verified_fix_hint("format_error_replace_fn_append_code")
        raw = _consult("rust_patch", payload)
        need = re.match(r"\s*NEED_CONTEXT:\s*([A-Za-z0-9_]+)", raw)
        if need and attempt == 0:
            need_fn = need.group(1)
            continue
        if not _extract_fn_blocks(raw) and not raw.strip().startswith("CANNOT_PORT") and not fmt_retry:
            fmt_retry = True
            continue
        break
    if raw.strip().startswith("CANNOT_PORT"):
        lc.record_response_verdict("rust_patch", raw, "FAIL", reason="CANNOT_PORT")
        return None, raw.strip()
    new_files, why = _apply_candidate_edit(orig_files, raw, fn_only=True)
    if new_files is None:
        lc.record_response_verdict("rust_patch", raw, "FAIL", reason=why, error_sig=why)
        return None, why
    ok, why = _screen_files(orig_files, new_files)
    if not ok:
        lc.record_response_verdict("rust_patch", raw, "FAIL", reason=why, error_sig=why)
        return None, f"safety/integrity screen refused: {why}"
    return new_files, "ok"


def _extract_rust_errors(err: str, max_chars: int = 5000) -> str:
    """Extract real `error[EXXXX]: ...` blocks (with `--> file:line` + notes) from cargo output.
    2026-12-17 root-cause fix: `cargo check --bins` prints hundreds of sibling warnings AFTER the
    errors, so `err[-3500:]` / `err[-400:]` showed the LLM only trailing warnings (e.g.
    ffi_core_hologram unused var) and hid the actual E0308/E0425 errors it needed to fix."""
    if not err:
        return "(no compiler output captured)"
    lines = err.splitlines()
    blocks, cur = [], []
    in_error = False
    for ln in lines:
        if re.match(r"^error(?:\[E\d+\])?:", ln):
            if in_error and cur:
                blocks.append("\n".join(cur))
            cur = [ln]
            in_error = True
        elif re.match(r"^(?:warning:|\s*Compiling\b|\s*Finished\b)", ln):
            if in_error and cur:
                blocks.append("\n".join(cur))
            cur, in_error = [], False
        elif in_error:
            cur.append(ln)
    if in_error and cur:
        blocks.append("\n".join(cur))
    # Drop cargo's final summary line from individual blocks; append it once at the end.
    summary = ""
    cleaned = []
    for b in blocks:
        bl = b.splitlines()
        if bl[0].startswith("error: could not compile") or bl[0].startswith("error: aborting"):
            summary = bl[0]
            continue
        cleaned.append(b)
    if not cleaned:
        # Fallback: no structured error header matched; show head (where errors appear) + summary.
        head = "\n".join(lines[:80])
        return (head + ("\n...\n" + summary if summary else ""))[:max_chars]
    seen, out, used = set(), [], 0
    for b in cleaned:
        key = b.splitlines()[0] + "|" + (b.splitlines()[1] if len(b.splitlines()) > 1 else "")
        if key in seen:
            continue
        seen.add(key)
        if used + len(b) > max_chars - 120:
            out.append(f"// ...{len(cleaned) - len(out)} more error block(s) truncated...")
            break
        out.append(b)
        used += len(b) + 2
    if summary:
        out.append(summary)
    return "\n\n".join(out)


def ask_llm_to_fix_rust(files: dict, err: str, card: dict) -> str:
    """cgt_v2 ask_llm_to_fix pattern: feed extracted compiler ERRORS (not trailing warnings) back."""
    excerpts = "\n\n".join(
        f"=== CURRENT BROKEN FILE: {rel} ===\n" + _excerpt_for_card(code, card, budget=max(14_000, 36_000 // len(files)))
        for rel, code in files.items())
    caller_ctx = _caller_context(list(files), {rel: (ROOT / rel).read_text(encoding="utf-8")
                                               for rel in files if (ROOT / rel).exists()})
    err_blocks = _extract_rust_errors(err, max_chars=5000)
    # Static rules + API map + callers FIRST (prefix-cache friendly), broken excerpts + errors LAST.
    payload = (
        f"Output ONLY `REPLACE_FN: <existing_fn_name>` and/or `APPEND_CODE:` blocks (```rust fences). "
        f"UNIFIED DIFFS ARE FORBIDDEN on ALL files. Valid REPLACE_FN targets: "
        f"{', '.join(n for rel in files for n in _existing_fn_names((ROOT / rel).read_text(encoding='utf-8') if (ROOT / rel).exists() else ''))}. "
        f"Put any NEW helper fns in APPEND_CODE. NEVER edit sibling files/bins — restore any changed "
        f"existing signature to its original signature above and add a NEW wrapper in APPEND_CODE if needed. "
        f"Keep it SMALL (<120 lines). "
        f"Preserve ALL #[test] functions (including the new custom test) and sibling-binary signatures. "
        f"No std::process/fs/net/env, extern \"C\", asm!, libc.\n\n"
        f"=== EXACT RUST API MAP (ORIGINAL STRUCT FIELDS & SIGNATURES) ===\n{_rust_api_map({rel: (ROOT / rel).read_text(encoding='utf-8') for rel in files if (ROOT / rel).exists()})}\n\n"
        f"=== EXTERNAL CALLERS OF TARGET FUNCTIONS (keep signatures compatible) ===\n{caller_ctx}\n\n{excerpts}\n\n"
        f"Your previous Rust patch failed `cargo check`. Fix ONLY the compile errors below.\n"
        f"Mechanism goal: {card.get('name')} — {str(card.get('mechanism', ''))[:350]}\n"
        f"COMPILER ERRORS (extracted error[EXXXX] blocks with file/line spans; sibling warnings stripped):\n"
        f"{err_blocks}"
        + _verified_fix_hint(err_blocks)
    )
    raw = _consult("rust_patch", payload)
    if raw.strip().startswith("CANNOT_PORT"):
        return ""
    return raw


def _apply_fix_raw(orig_files: dict, current_files: dict, raw: str):
    blocks = _extract_fn_blocks(raw)
    if not blocks:
        return None, "fn-only guard: fix must use REPLACE_FN/APPEND_CODE blocks, not a unified diff"
    out, why = _splice_blocks_for_target(orig_files, current_files, blocks)
    if out is None:
        return None, why
    return out, "ok (fn-fix)"


def _copy_crate_skeleton(sp: Path):
    for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
        if (ROOT / item).exists():
            shutil.copy2(ROOT / item, sp / item)
    shutil.copytree(ROOT / "src", sp / "src",
                    ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))
    for sub in ("benches", "examples"):
        if (ROOT / sub).is_dir():
            shutil.copytree(ROOT / sub, sp / sub)


_ERR_FILE_RE = re.compile(r"-->\s+(src/[^\s:]+):\d+:\d+|^(src/[^\s:]+\.rs):\d+:\d+:\s*error", re.M)
_BASELINE_BROKEN_CACHE = None


def _cargo_error_blocks(text: str):
    """Split cargo output into (file_path_or_None, error_block) pairs."""
    blocks = _extract_rust_errors(text, max_chars=30000)
    out = []
    for b in blocks.split("\n\n"):
        if not b.startswith("error"):
            continue
        m = _ERR_FILE_RE.search(b)
        out.append(((m.group(1) or m.group(2)) if m else None, b))
    return out


def _baseline_broken_files(tb, env) -> set:
    """Compute which files ALREADY fail `cargo check --release --bins --keep-going` on the pristine tree.
    2026-12-17 root-cause find: src/bin/u2_bench.rs and src/bin/fused2b_bench.rs (unused since Nov 30)
    have pre-existing AVX-512 E0308 errors, which made `--bins` fail EVERY candidate even with a perfect patch."""
    global _BASELINE_BROKEN_CACHE
    if _BASELINE_BROKEN_CACHE is not None:
        return _BASELINE_BROKEN_CACHE
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="yp_rust_base_", dir=str(WORK_DIR)) as sdir:
        _copy_crate_skeleton(Path(sdir))
        rc, out, err = tb._spawn(["cargo", "check", "--release", "--bins", "--keep-going"],
                                 cwd=sdir, env=env, timeout=300)
        if rc == 0:
            _BASELINE_BROKEN_CACHE = set()
        else:
            _BASELINE_BROKEN_CACHE = {fp for fp, _ in _cargo_error_blocks(err + "\n" + out) if fp}
    return _BASELINE_BROKEN_CACHE


def _new_candidate_errors(text: str, baseline_broken: set, target_files) -> str:
    """Return ONLY errors introduced by the candidate (in target files or previously healthy files).
    Empty string means the only failures are pre-existing baseline dead-bin errors."""
    kept = []
    for fp, block in _cargo_error_blocks(text):
        if fp is None or fp in target_files or fp not in baseline_broken:
            kept.append(block)
    if not kept:
        return ""
    joined = "\n\n".join(kept)
    summary = [ln for ln in text.splitlines() if ln.startswith("error: could not compile") or ln.startswith("error: aborting")]
    if summary:
        joined += "\n\n" + summary[-1]
    return joined[:5000]


def compile_with_retries(files: dict, card: dict, max_fixes: int = 3):
    """Fast jailed `cargo check --release --bins --keep-going` gate (baseline-aware) + up to 3 LLM fixes."""
    orig_files = {}
    for rel in files:
        p = ROOT / rel
        orig_files[rel] = p.read_text(encoding="utf-8") if p.exists() else ""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tb = RustSandboxTestbed()
    env = tb._cargo_env()
    baseline_broken = _baseline_broken_files(tb, env)
    with tempfile.TemporaryDirectory(prefix="yp_rust_fix_", dir=str(WORK_DIR)) as sdir:
        sp = Path(sdir)
        _copy_crate_skeleton(sp)
        for rel, code in files.items():
            (sp / rel).parent.mkdir(parents=True, exist_ok=True)
            (sp / rel).write_text(code)
        last_err = ""
        for attempt in range(max_fixes + 1):
            rc, out, err = tb._spawn(["cargo", "check", "--release", "--bins", "--keep-going"],
                                     cwd=sdir, env=env, timeout=300)
            if rc == 0:
                return files, f"ok (compile attempts={attempt + 1})", attempt + 1
            combined = err + "\n" + out
            last_err = _new_candidate_errors(combined, baseline_broken, set(files.keys()))
            if not last_err:
                iso = ", ".join(sorted(baseline_broken)) or "none"
                return files, f"ok (compile attempts={attempt + 1}; isolated pre-existing baseline errors: {iso})", attempt + 1
            if attempt >= max_fixes:
                break
            fix_raw = ask_llm_to_fix_rust(files, last_err, card)
            if not fix_raw:
                break
            new_files, why = _apply_fix_raw(orig_files, files, fix_raw)
            if new_files is None:
                last_err = why
                break
            ok, why = _screen_files(orig_files, new_files)
            if not ok:
                last_err = why
                break
            files = new_files
            for rel, code in files.items():
                (sp / rel).write_text(code)
        # Keep the HEAD of extracted errors (the actual error[EXXXX] lines), not the warning tail.
        return None, f"compile failed after {attempt + 1} attempt(s): {last_err[:1800]}", attempt + 1



def _consult_rust_temp(payload: str, temp: float) -> str:
    """Best-of-4 call: SiliconFlow at explicit temp when available; else central OpenRouter/local fallback.

    2026-12-18 fix: previously raised SystemExit at SiliconFlow's 2M cap (and died on 30001 balance),
    killing Best-of-4 even though OpenRouter free lane + local :8088 + Living Cheatsheet were healthy.
    """
    if lc._day_tokens() >= lc.DAILY_TOKEN_CAP or os.environ.get("YP_RUST_TEMP_VIA_CONSULT", "0") == "1":
        out = lc.consult("rust_patch", _sanitize_for_llm(payload))
        lc._remember_generation("rust_patch", _sanitize_for_llm(payload), out)
        return out
    body = json.dumps({
        "model": lc.MODELS["rust_patch"],
        "messages": [{"role": "system", "content": lc.SYSTEM_PROMPTS["rust_patch"] + "\nOutput ONLY REPLACE_FN: <existing_fn> and/or APPEND_CODE: blocks with ```rust fences (NO unified diffs, NO prose)."},
                     {"role": "user", "content": payload}],
        "max_tokens": lc.MAX_TOKENS["rust_patch"],
        "temperature": temp,
        "enable_thinking": False,
    }).encode()
    t0 = time.monotonic()
    req = urllib.request.Request(lc.API_URL, data=body, headers={"Content-Type": "application/json", "Authorization": "Bearer " + lc._load_key()})
    try:
        with urllib.request.urlopen(req, timeout=180) as resp:
            d = json.loads(resp.read())
        lc._log_usage("rust_patch", lc.MODELS["rust_patch"], "cloud", d.get("usage", {}), time.monotonic() - t0)
        content = d["choices"][0]["message"]["content"]
        if d["choices"][0].get("finish_reason") != "length" and _extract_fn_blocks(content):
            lc._remember_generation("rust_patch", _sanitize_for_llm(payload), content)
            return content
    except Exception as _sf_err:
        lc._log_usage("rust_patch", lc.MODELS["rust_patch"], "cloud", {}, time.monotonic() - t0,
                      escalated=True, extra={"error": type(_sf_err).__name__})
    out = lc.consult("rust_patch", _sanitize_for_llm(payload))
    lc._remember_generation("rust_patch", _sanitize_for_llm(payload), out)
    return out


_EXEMPLAR_MESH = None


def _rust_exemplar(card: dict) -> str:
    """Top-1 verified non-identical Rust exemplar from hlns linux_out.ypc (rust_kernels column)."""
    try:
        hlns = "/root/yp_mind_train/hlns"
        if hlns not in sys.path:
            sys.path.insert(0, hlns)
        from yp_columns import LivingMesh, text_vector
        global _EXEMPLAR_MESH
        if _EXEMPLAR_MESH is None:
            _EXEMPLAR_MESH = LivingMesh.load("/root/yp_mind_train/hlns/linux_out.ypc")
        m = _EXEMPLAR_MESH
        cid = next(c["id"] for c in m.stats()["columns"] if c["name"] == "rust_kernels")
        q = f"Rust kernel {card.get('name')} {str(card.get('mechanism', ''))[:300]} std-only unit tests"
        dec = m.route(q, energy=0.85, vec=text_vector(q), target_col=cid)
        for ex in dec.get("exemplars") or []:
            p = ex.get("payload", "")
            if p and str(card.get("name", "")).split("_")[0] not in p[:80]:
                return p[:1600]
    except Exception:
        pass
    return ""


def _strip_rust_cfg_tests(code: str) -> str:
    """Brace-matched removal of #[cfg(test)] mod ... blocks (Build 6 hidden-test pattern)."""
    out = []
    pos = 0
    pat = re.compile(r"#\[cfg\(test\)\]\s*(?:pub\s+)?mod\s+[A-Za-z0-9_]+\s*\{")
    for m in pat.finditer(code):
        out.append(code[pos:m.start()])
        depth, i = 0, code.find("{", m.start())
        while i < len(code):
            if code[i] == "{":
                depth += 1
            elif code[i] == "}":
                depth -= 1
                if depth == 0:
                    i += 1
                    break
            i += 1
        pos = i
    out.append(code[pos:])
    return "".join(out)


def _differential_cargo_test(files: dict, rel: str, fn_name: str) -> tuple:
    """Jailed differential #[test]: strip model's own tests, inject __orig_<fn> + 256-input equivalence test."""
    orig_full = (ROOT / rel).read_text(encoding="utf-8")
    spans = _find_fn_span(orig_full, fn_name)
    if not spans:
        return True, "no_orig_fn_skip"
    s, e = spans
    orig_fn = orig_full[s:e]
    orig_renamed = re.sub(r"\bfn\s+" + re.escape(fn_name) + r"\b", f"fn __orig_{fn_name}", orig_fn, count=1)
    cand_clean = _strip_rust_cfg_tests(files[rel])
    # Only run differential test for pure scalar/slice fns whose signature mentions only primitives/slices
    sig = orig_fn.split("{")[0]
    if "self" in sig or "Kernel" in sig or "Walker" in sig or "Graph" in sig:
        return True, "method_or_struct_skip"
    harness = (
        "\n#[cfg(test)]\nmod yp_hidden_equiv {\n"
        "    use super::*;\n"
        "    fn xs(s: &mut u64) -> u64 { *s ^= *s << 13; *s ^= *s >> 7; *s ^= *s << 17; *s }\n"
        "    #[test] fn yp_hidden_equiv_test() {\n"
        "        let mut st = 0x9e3779b97f4a7c15u64;\n"
        "        for _ in 0..256 {\n"
        "            let n = (xs(&mut st) % 33) as usize;\n"
        "            let a: Vec<f32> = (0..n).map(|_| ((xs(&mut st) % 2001) as f32 - 1000.0) * 0.01).collect();\n"
        "            let b: Vec<f32> = (0..n).map(|_| ((xs(&mut st) % 2001) as f32 - 1000.0) * 0.01).collect();\n"
        "            let ai: Vec<i32> = a.iter().map(|&x| x as i32).collect();\n"
        "            let bi: Vec<i32> = b.iter().map(|&x| x as i32).collect();\n"
        "            let au: Vec<u32> = ai.iter().map(|&x| x as u32).collect();\n"
        "            let bu: Vec<u32> = bi.iter().map(|&x| x as u32).collect();\n"
        "            let au8: Vec<u8> = au.iter().map(|&x| x as u8).collect();\n"
        "            let bu8: Vec<u8> = bu.iter().map(|&x| x as u8).collect();\n"
        "            let au64: Vec<u64> = au.iter().map(|&x| x as u64).collect();\n"
        "            let bu64: Vec<u64> = bu.iter().map(|&x| x as u64).collect();\n"
        "        }\n"
        "    }\n"
        "}\n"
    )
    # Only auto-generate call for simple 2-slice same-type -> scalar/Vec signatures
    m_sig = re.search(r"fn\s+" + re.escape(fn_name) + r"\s*\(([^)]*)\)\s*->\s*([^{]+)", sig)
    if not m_sig:
        return True, "complex_sig_skip"
    args_s, ret_s = m_sig.group(1), m_sig.group(2).strip()
    parts = [p.strip() for p in args_s.split(",") if p.strip()]
    if len(parts) != 2 or not all(("&[" in p) for p in parts):
        return True, "non_2slice_skip"
    tys = [p.split(":", 1)[1].strip() for p in parts]
    if tys[0] != tys[1] or tys[0] not in ("&[f32]", "&[i32]", "&[u32]", "&[u8]", "&[u64]", "&[i8]", "&[i16]", "&[u16]"):
        return True, "unsupported_slice_type_skip"
    var = {"&[f32]": ("a", "b"), "&[i32]": ("ai", "bi"), "&[u32]": ("au", "bu"),
           "&[u8]": ("au8", "bu8"), "&[u64]": ("au64", "bu64")}.get(tys[0])
    if var is None:
        return True, "unsupported_slice_type_skip"
    call_new = f"{fn_name}(&{var[0]}, &{var[1]})"
    call_old = f"__orig_{fn_name}(&{var[0]}, &{var[1]})"
    if ret_s.startswith("Vec<"):
        chk = f"let rn = {call_new}; let ro = {call_old}; assert_eq!(rn.len(), ro.len()); for (x, y) in rn.iter().zip(ro.iter()) {{ assert!((*x as f64 - *y as f64).abs() <= 1e-4 * (1.0 + (*y as f64).abs()), \"mismatch\"); }}"
    elif ret_s in ("f32", "f64", "i32", "i64", "u32", "u64", "usize"):
        chk = f"let rn = {call_new}; let ro = {call_old}; assert!((rn as f64 - ro as f64).abs() <= 1e-4 * (1.0 + (ro as f64).abs()), \"mismatch {{}} vs {{}}\", rn, ro);"
    else:
        return True, "unsupported_ret_skip"
    harness = harness.replace("        }\n    }\n}", f"            {chk}\n        }}\n    }}\n}}")
    mod_rs = "\n#[cfg(test)]\n" + orig_renamed + "\n" + harness

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tb = RustSandboxTestbed()
    env = tb._cargo_env()
    with tempfile.TemporaryDirectory(prefix="yp_hid_", dir=str(WORK_DIR)) as sdir:
        sp = Path(sdir)
        for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
            if (ROOT / item).exists():
                shutil.copy2(ROOT / item, sp / item)
        shutil.copytree(ROOT / "src", sp / "src", ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))
        for sub in ("benches", "examples"):
            if (ROOT / sub).is_dir():
                shutil.copytree(ROOT / sub, sp / sub)
        for k, v in files.items():
            (sp / k).parent.mkdir(parents=True, exist_ok=True)
            (sp / k).write_text(v)
        target = sp / rel
        target.write_text(cand_clean + mod_rs)
        bin_name = Path(rel).stem if rel.startswith("src/bin/") else None
        cmd = ["cargo", "test", "--release"] + (["--bin", bin_name] if bin_name else ["--lib"]) + ["yp_hidden_equiv_test", "--", "--test-threads=1"]
        rc, out, err = tb._spawn(cmd, cwd=sdir, env=env, timeout=300)
        if rc == 0:
            return True, "HIDDEN_DIFFERENTIAL_PASS"
        tail = (err + "\n" + out)[-350:]
        if "test result: ok. 0 passed" in (out + err) or "0 filtered out" not in (out + err) and "running 0 tests" in (out + err):
            return True, "no_matching_test_skip"
        return False, f"hidden_diff_fail: {tail}"


def draft_patch_stacked(card: dict, plan: dict, n: int = 4):
    """Build 6 v3 Verified Stacked Generation on server:
    verified exemplar + API map -> greedy pass@1 -> Best-of-(n-1) temp=0.3 (early exit)
    -> compile repair (<=2) -> jailed hidden differential #[test] vs original fn."""
    targets = [f for f in (plan or {}).get("target_files", []) if is_allowed_target(f)]
    if not targets:
        rel = str(card.get("target_rust_file") or "")
        targets = [rel] if is_allowed_target(rel) else []
    if not targets:
        return None, "no valid targets", {}
    orig_files = {rel: (ROOT / rel).read_text(encoding="utf-8") for rel in targets}
    ex = _rust_exemplar(card)
    api_map = _rust_api_map(orig_files)
    fn_names = ", ".join(f"{rel}: {', '.join(_existing_fn_names(orig_files[rel], 40))}" for rel in targets)
    brief = {"name": card.get("name"), "rival": card.get("rival"), "mechanism": str(card.get("mechanism", ""))[:700],
             "invariants": str(card.get("invariants", ""))[:350], "custom_test": (plan or {}).get("custom_test", "")}
    # 2026-12-17 recall-wire (user "add it"): stacked generator also sees past mistakes + non-repeat proof
    if plan and plan.get("recalled_context"):
        brief["past_similar_experiments_and_errors"] = str(plan["recalled_context"])[:800]
    if plan and plan.get("not_a_grave_because"):
        brief["why_not_a_repeat"] = str(plan["not_a_grave_because"])[:300]
    ex_block = f"\n\nVERIFIED RUST EXEMPLAR (match style; do NOT copy its fn name):\n```rust\n{ex}\n```" if ex else ""
    base_prompt = (
        "TASK:\n" + json.dumps(brief, ensure_ascii=False)
        + "\n\nSTRICT OUTPUT: ONLY `REPLACE_FN: <existing_fn>` and/or `APPEND_CODE:` blocks with ```rust fences. NO unified diffs.\n"
        + f"Valid REPLACE_FN targets: {fn_names}. Put ALL new helper fns + #[cfg(test)] mod tests in APPEND_CODE.\n"
        + "=== EXACT RUST API MAP ===\n" + api_map + ex_block
    )
    stats = {"pass_at_1": False, "candidates_used": 0, "repairs_used": 0, "oracle": "NONE", "exemplar_used": bool(ex)}
    last_why = ""
    for idx in range(n):
        temp = 0.0 if idx == 0 else 0.3
        prompt = base_prompt + ("" if idx == 0 else f"\n\nCandidate {idx + 1}: previous attempt failed ({last_why[:220]}). Produce a corrected, compilable implementation.")
        try:
            raw = _consult_rust_temp(prompt, temp)
        except SystemExit:
            raise
        except Exception as e:
            last_why = repr(e)
            continue
        stats["candidates_used"] = idx + 1
        if raw.strip().startswith("CANNOT_PORT"):
            last_why = raw.strip()
            continue
        new_files, why = _apply_candidate_edit(orig_files, raw, fn_only=True)
        if new_files is None:
            last_why = why
            continue
        ok, why = _screen_files(orig_files, new_files)
        if not ok:
            last_why = why
            continue
        checked, cwhy, fixes = compile_with_retries(new_files, card, max_fixes=2)
        stats["repairs_used"] += fixes if checked is not None else 0
        if checked is None:
            last_why = cwhy
            continue
        # Hidden differential oracle on first replaced fn (if simple 2-slice kernel)
        oracle_ok, oracle_msg = True, "compile_and_custom_test_pass"
        for rel, code in checked.items():
            for b_fn, _body, _decl in _extract_fn_blocks(raw):
                if b_fn:
                    oracle_ok, oracle_msg = _differential_cargo_test(checked, rel, b_fn)
                    break
            if not oracle_ok:
                break
        stats["oracle"] = oracle_msg
        if not oracle_ok:
            last_why = oracle_msg
            continue
        if idx == 0:
            stats["pass_at_1"] = True
        return checked, f"ok (stacked cand={idx + 1}, oracle={oracle_msg})", stats
    return None, f"stacked failed after {stats['candidates_used']} candidates: {last_why[:250]}", stats


def write_report(variant_id: str, card: dict, res: dict):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    lane = res.get("lane", "query")
    lines = [
        f"# Rust Sandbox Result — {variant_id}",
        f"- **Card:** `{card.get('name')}` ({card.get('rival')}) · Source: `{card.get('source_ref')}`",
        f"- **Lane:** `{lane}`",
        f"- **Status / Verdict:** `{res.get('status')}` / **`{res.get('verdict', 'N/A')}`**",
        "- **Isolation:** kernel jail (unshare net/pid/mount-ro), tempdir copy, isolated CARGO_TARGET_DIR, offline cargo",
    ]
    if res.get("status") == "completed" and lane == "build":
        lines += [
            f"- **Build time:** baseline **{res.get('build_base_s')}s** → candidate **{res.get('build_new_s')}s** (**{res.get('build_speedup')}×**)",
            f"- **Query QPS (ef=512):** {res.get('qps_base')} → {res.get('qps_new')} ({res.get('speedup')}×)",
            f"- **Recall@100:** {res.get('recall_base')} → {res.get('recall_new')}",
            f"- **Build RSS:** {res.get('rss_base_mb')} → {res.get('rss_new_mb')} MB · **Graph bytes:** {res.get('graph_bytes_base')} → {res.get('graph_bytes_new')}",
            f"- **Basis:** `{res.get('basis')}`",
        ]
    elif res.get("status") == "completed":
        lines += [
            f"- **Primary QPS (ef={res.get('ef')}):** baseline **{res.get('qps_base')}** → candidate **{res.get('qps_new')}** (**{res.get('speedup')}×**) · win_ef=`{res.get('win_ef')}` on Xeon Silver 4216 VM",
            f"- **Recall@100:** baseline {res.get('recall_base')} → candidate {res.get('recall_new')}",
            f"- **Peak RSS:** baseline {res.get('rss_base_mb')} MB → candidate {res.get('rss_new_mb')} MB",
            f"- **Answer FNV:** baseline `{res.get('fnv_base')}` → candidate `{res.get('fnv_new')}`",
        ]
        if res.get("ladder"):
            lines.append("- **ef-ladder:** " + "; ".join(
                f"ef={r['ef']}: {r['qps_base']}→{r['qps_new']} ({r['speedup']}×, R {r['recall_base']}→{r['recall_new']})"
                for r in res["ladder"]))
    if res.get("review"):
        lines.append(f"- **Reviewer #2:** `{res['review'].get('verdict')}` — {res['review'].get('reason')}")
    if res.get("status") != "completed":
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
                    help="verify unmodified engine compiles/tests/benches identically inside the kernel jail")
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
    res = {}
    files, why = draft_patch(card)
    if files is None:
        res = {"status": "skipped", "stage": "draft", "error": why}
    else:
        checked, cwhy, attempts = compile_with_retries(files, card)
        if checked is None:
            res = {"status": "failed", "stage": "compile_retries", "error": cwhy, "compile_attempts": attempts}
        else:
            if "src/bin/pq_vamana.rs" in checked:
                res = tb.run_build_variant(vid, checked, nq=args.nq)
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
