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
    return lc.consult(prompt_class, _sanitize_for_llm(payload))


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
    """Parse `REPLACE_FN: <name>` / `APPEND_CODE:` blocks from LLM output."""
    blocks = []
    pat = re.compile(r"(?m)^(REPLACE_FN:\s*([A-Za-z0-9_]+)|APPEND_CODE:[^\n]*)\s*\n(.*?)(?=^(?:REPLACE_FN:|APPEND_CODE:)|\Z)", re.S)
    for m in pat.finditer(raw.strip()):
        header, body = m.group(1), m.group(3).strip()
        fn_name = m.group(2) if header.startswith("REPLACE_FN") else None
        body = re.sub(r"^```(?:rust|rs)?\s*|\s*```$", "", body, flags=re.I | re.S).strip()
        if body:
            blocks.append((fn_name, body))
    return blocks


def _apply_candidate_edit(orig_files: dict, raw: str, fn_only: bool = False):
    """Accept EITHER function-level REPLACE_FN/APPEND_CODE blocks OR a unified diff (diffs refused if fn_only)."""
    blocks = _extract_fn_blocks(raw)
    if not blocks and (fn_only or _is_large_target(orig_files)):
        return None, "large-file guard: unified diffs are forbidden on >400-line Rust files; output REPLACE_FN/APPEND_CODE blocks only"
    if blocks:
        # Group blocks by target file (single-file REPLACE_FN applies to the primary target;
        # `REPLACE_FN: <file>:<fn>` or APPEND_CODE: <file> supports multi-file)
        by_file = {rel: [] for rel in orig_files}
        default_rel = next(iter(orig_files))
        for fn_name, body in blocks:
            by_file[default_rel].append((fn_name, body))
        out = {}
        for rel, blks in by_file.items():
            if not blks:
                out[rel] = orig_files[rel]
                continue
            new_code, why = _splice_fn_blocks(orig_files[rel], blks)
            if new_code is None:
                return None, why
            out[rel] = new_code
        return out, "ok (fn-level)"
    diff = extract_diff(raw)
    if not diff:
        return None, "LLM returned neither REPLACE_FN/APPEND_CODE blocks nor a unified diff"
    return _apply_diff_multi(orig_files, diff)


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
    large = _is_large_target(orig_files)
    fn_list = "\n".join(f"  {rel}: " + ", ".join(_existing_fn_names(orig_files[rel])) for rel in targets)
    if large:
        rules = (
            f"\n\nPATCH RULES (STRICT — LARGE FILE >400 LINES: UNIFIED DIFFS ARE FORBIDDEN):\n"
            f"Output ONLY one or more of these exact block headers (NO prose, NO ---/+++ /@@ diffs):\n"
            f"REPLACE_FN: <exact_existing_fn_name>\n```rust\n<COMPLETE replacement function, from attrs/pub/unsafe fn ... to closing brace>\n```\n"
            f"APPEND_CODE:\n```rust\n<NEW helper fns / new kernels / structs / #[cfg(test)] mod tests with your required custom #[test]>\n```\n"
            f"CRITICAL: Use REPLACE_FN ONLY for names in EXISTING FUNCTIONS below. To ADD any NEW function (even a helper), "
            f"you MUST put it inside APPEND_CODE — never REPLACE_FN a new name (it fails with 'target not found').\n"
            f"EXISTING FUNCTIONS (the ONLY valid REPLACE_FN targets):\n{fn_list}\n"
        )
    else:
        rules = (
            f"\n\nPATCH RULES (two accepted formats):\n"
            f"FORMAT 1 (PREFERRED for existing functions): output one or more blocks:\n"
            f"REPLACE_FN: <exact_fn_name>\n```rust\n<COMPLETE new function, from attrs/pub/unsafe fn ... to closing brace>\n```\n"
            f"APPEND_CODE:\n```rust\n<new helper fns / structs / #[cfg(test)] mod tests with your required custom #[test]>\n```\n"
            f"FORMAT 2 (for multi-file edits): a unified diff (--- a/<path> / +++ b/<path>) with 3 lines of EXACT VERBATIM context.\n"
        )
    rules += (
        f"Keep changes SMALL (<140 changed lines total). NEVER include [LINES ...] markers. "
        f"SIMD `unsafe` (std::arch/core::arch intrinsics, aligned loads/alloc) and `macro_rules!` ARE allowed; "
        f"std::process/fs/net/env, extern \"C\", asm!, libc, include_*! are FORBIDDEN. "
        f"YOU MUST INCLUDE the required custom #[test] function proving the mechanism's invariant. "
        f"CRITICAL: `cargo check --bins` compiles ALL sibling binaries too — preserve every function signature "
        f"used by EXTERNAL CALLERS below (or add a compatible wrapper / update all callers). "
        f"If a needed function is NOT shown above, output exactly: NEED_CONTEXT: <exact_function_name>."
    )
    caller_ctx = _caller_context(targets, orig_files)
    raw, need_fn, fmt_retry = "", "", False
    per_budget = max(16_000, 40_000 // len(targets))
    for attempt in range(3):
        excerpts = "\n\n".join(
            f"=== TARGET FILE: {rel} ===\n" + _excerpt_for_card(orig_files[rel], card, budget=per_budget, extra_fn=need_fn)
            for rel in targets)
        api_map = _rust_api_map(orig_files)
        payload = ("MECHANISM CARD + EXPERIMENT PLAN:\n" + json.dumps(brief, ensure_ascii=False)
                   + rules + "\n\n=== EXACT RUST API MAP (USE THESE EXACT STRUCT FIELDS & SIGNATURES) ===\n"
                   + api_map + "\n\n=== EXTERNAL CALLERS OF TARGET FUNCTIONS (keep signatures compatible) ===\n"
                   + caller_ctx + "\n\n" + excerpts)
        if fmt_retry:
            payload += ("\n\nFORMAT ERROR IN YOUR PREVIOUS ANSWER: unified diffs / prose are REJECTED on this large file. "
                        "Re-output the SAME fix using ONLY `REPLACE_FN: <existing_fn>` and/or `APPEND_CODE:` blocks with ```rust fences.")
        raw = _consult("rust_patch", payload)
        need = re.match(r"\s*NEED_CONTEXT:\s*([A-Za-z0-9_]+)", raw)
        if need and attempt == 0:
            need_fn = need.group(1)
            continue
        if large and not _extract_fn_blocks(raw) and not raw.strip().startswith("CANNOT_PORT") and not fmt_retry:
            fmt_retry = True
            continue
        break
    if raw.strip().startswith("CANNOT_PORT"):
        return None, raw.strip()
    new_files, why = _apply_candidate_edit(orig_files, raw)
    if new_files is None:
        return None, why
    ok, why = _screen_files(orig_files, new_files)
    if not ok:
        return None, f"safety/integrity screen refused: {why}"
    return new_files, "ok"


def ask_llm_to_fix_rust(files: dict, err: str, card: dict) -> str:
    """cgt_v2 ask_llm_to_fix pattern: feed compiler diagnostics back for a corrective diff."""
    excerpts = "\n\n".join(
        f"=== CURRENT BROKEN FILE: {rel} ===\n" + _excerpt_for_card(code, card, budget=max(14_000, 36_000 // len(files)))
        for rel, code in files.items())
    caller_ctx = _caller_context(list(files), {rel: (ROOT / rel).read_text(encoding="utf-8")
                                               for rel in files if (ROOT / rel).exists()})
    payload = (
        f"Your previous Rust patch failed `cargo check`. Fix ONLY the compile errors.\n"
        f"Mechanism goal: {card.get('name')} — {str(card.get('mechanism', ''))[:350]}\n"
        f"COMPILER DIAGNOSTICS (tail):\n{err[-3500:]}\n\n"
        f"=== EXACT RUST API MAP (ORIGINAL STRUCT FIELDS & SIGNATURES) ===\n{_rust_api_map({rel: (ROOT / rel).read_text(encoding='utf-8') for rel in files if (ROOT / rel).exists()})}\n\n"
        f"=== EXTERNAL CALLERS OF TARGET FUNCTIONS (keep signatures compatible) ===\n{caller_ctx}\n\n{excerpts}\n\n"
        + (f"Output ONLY `REPLACE_FN: <existing_fn_name>` and/or `APPEND_CODE:` blocks (```rust fences). "
         f"UNIFIED DIFFS ARE FORBIDDEN on this large file. Valid REPLACE_FN targets: "
         f"{', '.join(n for rel in files for n in _existing_fn_names((ROOT / rel).read_text(encoding='utf-8') if (ROOT / rel).exists() else ''))}. "
         f"Put any NEW helper fns in APPEND_CODE. "
         if _is_large_target(files) else
         f"Output EITHER `REPLACE_FN: <fn_name>` + ```rust <complete new function> ``` blocks "
         f"(PREFERRED — brace-matched, no line drift) OR a unified diff (--- a/<path> / +++ b/<path>) "
         f"with 3 lines of EXACT VERBATIM context. ") +
        f"Keep it SMALL (<120 lines). "
        f"Preserve ALL #[test] functions (including the new custom test) and sibling-binary signatures. "
        f"No std::process/fs/net/env, extern \"C\", asm!, libc."
    )
    raw = _consult("rust_patch", payload)
    if raw.strip().startswith("CANNOT_PORT"):
        return ""
    return raw


def _apply_fix_raw(orig_files: dict, current_files: dict, raw: str):
    blocks = _extract_fn_blocks(raw)
    if not blocks and _is_large_target(orig_files):
        return None, "large-file guard: fix must use REPLACE_FN/APPEND_CODE blocks, not a unified diff"
    if blocks:
        default_rel = next(iter(current_files))
        by_file = {rel: [] for rel in current_files}
        for fn_name, body in blocks:
            by_file[default_rel].append((fn_name, body))
        out = {}
        for rel, blks in by_file.items():
            if not blks:
                out[rel] = current_files[rel]
                continue
            new_code, why = _splice_fn_blocks(current_files[rel], blks)
            if new_code is None:
                return None, why
            out[rel] = new_code
        return out, "ok (fn-fix)"
    diff = extract_diff(raw)
    if not diff:
        return None, "fix returned neither REPLACE_FN nor unified diff"
    return _apply_diff_multi(current_files, diff)


def compile_with_retries(files: dict, card: dict, max_fixes: int = 3):
    """Fast jailed `cargo check --release --bins` gate with up to 3 LLM compile-fix retries."""
    orig_files = {}
    for rel in files:
        p = ROOT / rel
        orig_files[rel] = p.read_text(encoding="utf-8") if p.exists() else ""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    tb = RustSandboxTestbed()
    env = tb._cargo_env()
    with tempfile.TemporaryDirectory(prefix="yp_rust_fix_", dir=str(WORK_DIR)) as sdir:
        sp = Path(sdir)
        for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
            if (ROOT / item).exists():
                shutil.copy2(ROOT / item, sp / item)
        shutil.copytree(ROOT / "src", sp / "src",
                        ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))
        for sub in ("benches", "examples"):
            if (ROOT / sub).is_dir():
                shutil.copytree(ROOT / sub, sp / sub)
        for rel, code in files.items():
            (sp / rel).parent.mkdir(parents=True, exist_ok=True)
            (sp / rel).write_text(code)
        last_err = ""
        for attempt in range(max_fixes + 1):
            rc, out, err = tb._spawn(["cargo", "check", "--release", "--bins"],
                                     cwd=sdir, env=env, timeout=300)
            if rc == 0:
                return files, f"ok (compile attempts={attempt + 1})", attempt + 1
            last_err = (err + "\n" + out)[-3500:]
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
        return None, f"compile failed after {attempt + 1} attempt(s): {last_err[-400:]}", attempt + 1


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
