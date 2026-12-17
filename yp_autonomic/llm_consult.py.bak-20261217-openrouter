#!/usr/bin/env python3
"""llm_consult — the organism's API brain (connection-map nerve #16).

User-approved 2026-11-30 (Option A: DeepSeek via SiliconFlow; privacy scope confirmed
as proposed in /root/yp_kimi/reports/20261130_151200_brain_option_A_handoff.txt).

ONE gate for every LLM call the organism makes:

    from yp_autonomic.llm_consult import consult
    text = consult("mutation_design", payload_text)

- prompt_class: "mutation_design" (strong model) | "gap_analysis" (cheap model) | "ping"
- PRIVACY: the redaction gate (_privacy_gate) is the single auditable choke point.
  Allowed to leave the box: autopoiesis Python source, proposal text, telemetry summaries.
  NEVER: crown/YPC Rust engine internals, ledger/measurement content, secrets, personal data.
  The gate REFUSES loudly on violation — it does not silently redact.
- Key: /root/.alfred_secrets/siliconflow in KEY=value format (judge_qwen3_gt.py convention).
- Cost discipline: every call appends to logs/llm_consult_tokens.jsonl; a monthly token
  ceiling (LLM_MONTHLY_TOKEN_CAP, default 2,000,000) stops the brain LOUDLY when reached.
- Retries x3 with backoff; timeout; failures raise — silent completion is forbidden (P27).
- PROPOSE-ONLY: this module never writes to the project tree. Callers decide what happens
  to the returned text; the sandbox / Court / human gates are unchanged.
"""
import json
import os
import re
import time
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
KEY_FILE = Path("/root/.alfred_secrets/siliconflow")
TOKEN_LOG = BASE_DIR / "logs" / "llm_consult_tokens.jsonl"
API_URL = "https://api.siliconflow.com/v1/chat/completions"

MODELS = {
    "mutation_design": "deepseek-ai/DeepSeek-V4-Pro",
    "gap_analysis": "deepseek-ai/DeepSeek-V4.1-Flash",
    "mechanism_extract": "deepseek-ai/DeepSeek-V4.1-Flash",
    "mechanism_judge": "deepseek-ai/DeepSeek-V4-Pro",
    "rust_patch": "deepseek-ai/DeepSeek-V4-Pro",
    "scientist_plan": "deepseek-ai/DeepSeek-V4-Pro",
    "ping": "deepseek-ai/DeepSeek-V4.1-Flash",
}
MAX_TOKENS = {"mutation_design": 6000, "gap_analysis": 3000, "mechanism_extract": 2500,
              "mechanism_judge": 3000, "rust_patch": 6000, "scientist_plan": 2500, "ping": 8}
# DeepSeek-V4 reasons by default; disable thinking for strict-JSON / unified-diff outputs
EXTRA_BODY = {"mechanism_extract": {"enable_thinking": False},
              "mechanism_judge": {"enable_thinking": False},
              "rust_patch": {"enable_thinking": False},
              "scientist_plan": {"enable_thinking": False}}
MAX_PAYLOAD_CHARS = 50_000  # cost guard: sandbox takes full files; big targets stay human
# 2026-12-13 user word (Goal #26 rival study): monthly cap raised 2M -> 10M; 1M/day stop unchanged
MONTHLY_TOKEN_CAP = int(os.environ.get("LLM_MONTHLY_TOKEN_CAP", "10000000"))
# 2026-12-14 14:20 CST user word ("start it now why 08:00 CST???" -> "2M every day"):
# daily budget raised 1M -> 2M tokens/day (monthly cap stays 10M). Halt loudly at the ceiling.
DAILY_TOKEN_CAP = int(os.environ.get("LLM_DAILY_TOKEN_CAP", "2000000"))

# Single auditable privacy choke point. Refuse, never silently redact.
FORBIDDEN_MARKERS = (
    "alfred_secrets", "sk-", "/root/crown", "crown.rs", "ypc_v1", "ypc_mt",
    "MEASUREMENT_LEDGER", "payload_glove", "gt100_glove", "proof_of_life_chain",
)

SYSTEM_PROMPTS = {
    "mutation_design": (
        "You are the mutation designer for the Yellow Phoenix autopoiesis organism "
        "(Python self-tending system). Given a mutation proposal and the current source "
        "of the target file, output the COMPLETE new content of that one file — no "
        "markdown fences, no commentary. CRITICAL: preserve the entire existing file — "
        "every class, function, constant, and import that exists today MUST still exist "
        "in your output with the same names (other modules import them). Change ONLY "
        "the lines the proposal requires; never rewrite from scratch. Keep the change "
        "minimal, stdlib-only, and consistent with the file's existing style. If the "
        "proposal cannot be realized safely in one file, output exactly: "
        "CANNOT_REALIZE: <one-line reason>."
    ),
    "gap_analysis": (
        "You are the gap analyst for the Yellow Phoenix autopoiesis organism. Given "
        "learning goals distilled from the system's own low-confidence diary entries, "
        "rank them by leverage and specify the first concrete step for each of the top "
        "three. Be terse and concrete. This output is advisory only; a human gate decides."
    ),
    "mechanism_extract": (
        "You are the rival-mechanism extractor for the Yellow Phoenix vector-search engine "
        "(Rust 2-bit quantized graph ANN with exact f32 re-ranking). Given PUBLIC third-party "
        "source code or paper excerpts (MIT/Apache/BSD rivals), extract concrete speed/memory/"
        "recall mechanisms worth studying. Output ONLY a JSON array (no markdown fences, no prose). "
        "Each item MUST have keys: name (short slug), rival, source_ref (exact repo:file:function "
        "or paper section from the excerpt — never invent citations), license, mechanism "
        "(2-4 sentences on HOW it works), invariants (what must hold for correctness), "
        "target_rust_file (one of src/glove2_kernel.rs, src/bin/glove_engine.rs, "
        "src/bin/pq_vamana.rs, or none), expected_effect ({\"qps\": \"...\", \"recall\": \"...\", "
        "\"ram\": \"...\"} — every gain MUST be prefixed UNVERIFIED-ESTIMATE:), risk (low|medium|high), "
        "impl_sketch (1-3 concrete Rust implementation steps). If no real mechanism is present, "
        "output []."
    ),
    "mechanism_judge": (
        "You are an independent, skeptical staff Rust ANN engineer judging rival mechanism "
        "cards for YellowPhoenixOne (single-core Rust 2-bit quantized Vamana walk with ITQ "
        "rotation, exact f32 re-rank, Heap4Min/Max candidate queues, AVX-512 FMA generic-d "
        "kernel, mmap f32 payload; NO metadata filter, NO live delete, single-threaded walk). "
        "Given the banked/killed lever list and candidate cards, output ONLY a JSON array "
        "(no prose/fences) with one object per card: {\"name\": exact card name, "
        "\"judge_verdict\": one of TOP5|WORTH_TESTING|DUPLICATE|NOT_PORTABLE, \"priority\": 1-5, "
        "\"reason\": 1-2 blunt sentences on novelty vs Yellow AND writer/reader invariant risk, "
        "\"expected_gain_label\": \"UNVERIFIED\"}. Pick at most 5 TOP5 cards — real, non-duplicate, "
        "portable mechanisms likely to improve single-core QPS, recall, or RAM."
    ),
    "rust_patch": (
        "You are a careful Rust systems engineer drafting a CANDIDATE patch for an ISOLATED "
        "sandbox benchmark of YellowPhoenixOne. Given one mechanism card and the current "
        "target Rust file, output ONLY a unified diff (no markdown fences, no prose) that "
        "applies cleanly with `git apply` inside a temporary copy. Preserve all existing "
        "public functions, structs, and behavior unless the mechanism requires changing "
        "them; keep changes minimal, dependency-free (std + existing crate modules only), "
        "and memory-safe (no new unsafe unless strictly required and bounds-checked). "
        "If the mechanism cannot be ported cleanly to this file, output exactly: "
        "CANNOT_PORT: <one-line reason>."
    ),
    "scientist_plan": (
        "You are the principal research scientist for YellowPhoenixOne (Rust ANN engine). "
        "Given one rival mechanism card and recent lab-notebook lessons, design ONE falsifiable "
        "experiment and output ONLY strict JSON (no markdown fences, no prose): "
        "{\"hypothesis\": \"...\", \"lane\": \"query\"|\"build\", \"target_files\": [\"src/...\"], "
        "\"primary_ef\": 512, \"expected_metric\": \"...\", \"invariants\": [\"...\"], "
        "\"custom_test\": \"exact #[test] fn name + what invariant/edge case it proves\"}. "
        "Rules: lane='query' for walk/distance/SIMD/heap/refine changes (src/bin/glove_engine.rs "
        "and/or src/glove2_kernel.rs); lane='build' for graph-construction/PQ-training changes "
        "(src/bin/pq_vamana.rs). Prefer primary_ef=512 for walk-heavy mechanisms and 5120 for "
        "distance-heavy ones. Never repeat a lever or mistake in the lab-notebook lessons. "
        "Keep the change minimal (<120 diff lines) and dependency-free."
    ),
    "ping": "You are a connectivity check. Answer with exactly what is asked.",
}


def _load_key() -> str:
    if not KEY_FILE.exists():
        raise RuntimeError(f"LLM key file missing: {KEY_FILE} — brain offline, loudly.")
    return KEY_FILE.read_text().split("=", 1)[1].split()[0]


def _privacy_gate(payload: str) -> str:
    if len(payload) > MAX_PAYLOAD_CHARS:
        raise ValueError(f"privacy/cost gate: payload {len(payload)} chars > {MAX_PAYLOAD_CHARS} cap")
    low = payload.lower()
    for marker in FORBIDDEN_MARKERS:
        if marker == "sk-":
            # 2026-12-14 fix: bare 'sk-' false-positived on hyphenated code words; match real API keys
            if re.search(r"\bsk-[A-Za-z0-9_-]{14,}", payload):
                raise ValueError("privacy gate REFUSED payload containing forbidden marker: 'sk-<api-key>'")
            continue
        if marker.lower() in low:
            raise ValueError(f"privacy gate REFUSED payload containing forbidden marker: {marker!r}")
    return payload


# ---- Local server LLM (llama.cpp Qwen2.5-Coder-7B on 127.0.0.1:8088; user word 2026-12-14) ----
LOCAL_API_URL = os.environ.get("YP_LOCAL_LLM_URL", "http://127.0.0.1:8088/v1/chat/completions")
LOCAL_HEALTH_URL = LOCAL_API_URL.replace("/v1/chat/completions", "/health")
LOCAL_MODEL_NAME = "local/Qwen2.5-Coder-7B-Instruct-Q4_K_M"
LOCAL_ENABLED = os.environ.get("YP_LOCAL_LLM", "1") == "1"
LOCAL_FIRST_CLASSES = {"mechanism_extract", "gap_analysis", "ping", "scientist_plan", "rust_patch"}
_LOCAL_MAX_OUT = {"ping": 16, "gap_analysis": 140, "mechanism_extract": 1200, "scientist_plan": 500, "rust_patch": 2500}
_HEALTH_CACHE = {"ts": 0.0, "ok": False}


def _sum_tokens(since_prefix: str, local: bool) -> int:
    if not TOKEN_LOG.exists():
        return 0
    total = 0
    for line in TOKEN_LOG.read_text().splitlines():
        try:
            rec = json.loads(line)
            if not rec.get("ts", "").startswith(since_prefix):
                continue
            if (rec.get("provider", "cloud") == "local") == local:
                total += int(rec.get("total_tokens", 0))
        except Exception:
            continue
    return total


def _month_tokens() -> int:
    """CLOUD tokens this month (local tokens never consume the cloud monthly cap)."""
    return _sum_tokens(time.strftime("%Y-%m"), local=False)


def _day_tokens() -> int:
    """CLOUD tokens today (local tokens never consume the cloud daily cap)."""
    return _sum_tokens(time.strftime("%Y-%m-%d"), local=False)


def _day_local_tokens() -> int:
    return _sum_tokens(time.strftime("%Y-%m-%d"), local=True)


def _month_local_tokens() -> int:
    return _sum_tokens(time.strftime("%Y-%m"), local=True)


def _log_usage(prompt_class: str, model: str, provider: str, usage: dict, latency_s: float, escalated: bool = False):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "class": prompt_class,
           "model": model, "provider": provider,
           "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
           "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
           "total_tokens": int(usage.get("total_tokens", 0) or 0),
           "latency_s": round(latency_s, 2)}
    if escalated:
        rec["escalated_to_cloud"] = True
    TOKEN_LOG.parent.mkdir(parents=True, exist_ok=True)
    with TOKEN_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def _local_healthy() -> bool:
    now = time.monotonic()
    if now - _HEALTH_CACHE["ts"] < 10.0:
        return _HEALTH_CACHE["ok"]
    try:
        with urllib.request.urlopen(LOCAL_HEALTH_URL, timeout=1.5) as r:
            ok = r.status == 200 and b'"ok"' in r.read()
    except Exception:
        ok = False
    _HEALTH_CACHE.update({"ts": now, "ok": ok})
    return ok


def _local_output_usable(prompt_class: str, text: str) -> bool:
    s = (text or "").strip()
    if not s:
        return False
    if prompt_class == "ping":
        return True
    if prompt_class in ("mechanism_extract", "scientist_plan"):
        return ("[" in s and "]" in s) or ("{" in s and "}" in s)
    if prompt_class == "rust_patch":
        if s.startswith("CANNOT_PORT"):
            return False  # 7B gives up more easily than V4-Pro — escalate to cloud
        return ("REPLACE_FN:" in s or "APPEND_CODE:" in s or "--- a/" in s)
    return True


def _blanket_observe(prompt_class: str, payload: str, provider: str, latency_s: float,
                     ok: bool, escalated: bool = False):
    """Living Nervous Blanket v0 (shadow mode, fail-safe, <1 ms; user vision 2026-12-14)."""
    try:
        import sys as _sys
        from pathlib import Path as _Path
        _bp = "/root/yp_mind_train"
        if _bp not in _sys.path:
            _sys.path.insert(0, _bp)
        import blanket_v0
        blanket_v0.observe(prompt_class, payload, provider, latency_s, ok, escalated)
    except Exception:
        pass


def _try_local(prompt_class: str, payload: str):
    """Returns usable local text, or None to escalate to cloud."""
    t0 = time.monotonic()
    max_out = _LOCAL_MAX_OUT.get(prompt_class, min(MAX_TOKENS[prompt_class], 2000))
    if prompt_class == "scientist_plan" and os.environ.get("YP_LOCAL_MAX_PLAN"):
        max_out = int(os.environ["YP_LOCAL_MAX_PLAN"])
    elif prompt_class == "rust_patch" and os.environ.get("YP_LOCAL_MAX_PATCH"):
        max_out = int(os.environ["YP_LOCAL_MAX_PATCH"])
    body_dict = {
        "model": LOCAL_MODEL_NAME,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[prompt_class]},
            {"role": "user", "content": payload},
        ],
        "max_tokens": max_out,
        "temperature": 0.15,
        "cache_prompt": True,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    if prompt_class == "scientist_plan":
        body_dict["response_format"] = {"type": "json_object"}
    elif prompt_class == "gap_analysis":
        body_dict["stop"] = ["\n\n"]  # thought_loop expects TARGET/DESCRIPTION/RATIONALE lines
    body = json.dumps(body_dict).encode()
    timeout_s = 240 if prompt_class == "gap_analysis" else 900
    try:
        req = urllib.request.Request(LOCAL_API_URL, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read())
        content = data["choices"][0]["message"]["content"]
        usable = _local_output_usable(prompt_class, content)
        _lat = time.monotonic() - t0
        _log_usage(prompt_class, LOCAL_MODEL_NAME, "local", data.get("usage", {}),
                   _lat, escalated=not usable)
        _blanket_observe(prompt_class, payload, "local", _lat, usable, escalated=not usable)
        return content if usable else None
    except Exception:
        _lat = time.monotonic() - t0
        _log_usage(prompt_class, LOCAL_MODEL_NAME, "local", {}, _lat, escalated=True)
        _blanket_observe(prompt_class, payload, "local", _lat, False, escalated=True)
        _HEALTH_CACHE["ok"] = False
        return None



def _vam_plan_wrap(prompt_class: str, payload: str):
    """Opt-in (YP_VAM_WRAP=1) Verified Associative Memory hook for scientist_plan.

    Returns (cached_content_or_None, record_fn). Fail-soft: any error disables VAM for this call.
    Shortcut requires near-exact verified exemplar (top_exemplar_score >= 0.98) + verify_plan pass.
    """
    if os.environ.get("YP_VAM_WRAP", "0") != "1" or prompt_class != "scientist_plan":
        return None, lambda _content: None
    try:
        import sys as _sys
        from pathlib import Path as _Path
        hlns = _Path("/root/yp_mind_train/hlns")
        if str(hlns) not in _sys.path:
            _sys.path.insert(0, str(hlns))
        from yp_columns import LivingMesh, text_vector, EXTERNAL_SCHEMA
        from living_wrap import verify_plan
        mesh_path = hlns / "mesh_state" / "server_plans.ypc"
        mesh = LivingMesh.load(mesh_path) if mesh_path.exists() else LivingMesh(base=64)
        st = mesh.stats()
        cols = {c["name"]: c["id"] for c in st.get("columns", [])}
        cid = cols.get("scientist_plans")
        if cid is None:
            cid = mesh.add_column("scientist_plans", "planning",
                                  centroid_text="scientist plan strict 9 key JSON lane target_files primary_ef rust ann vector search")
        vec = text_vector(payload[:1200])
        dec = mesh.route(payload[:1200], energy=0.85, vec=vec, target_col=cid)
        exs = dec.get("exemplars") or []
        if dec.get("shortcut_allowed") and exs and dec.get("top_exemplar_score", 0.0) >= 0.98:
            cand = exs[0].get("payload", "")
            ok, _, _ = verify_plan(cand)
            if ok:
                return cand, lambda _content: None

        def _record(content: str):
            try:
                ok, _, _ = verify_plan(content)
                if ok:
                    mesh.record_outcome(cid, payload[:1200], content, "SCHEMA_9KEY_VERIFIED",
                                        True, EXTERNAL_SCHEMA, vec=vec)
                    mesh_path.parent.mkdir(parents=True, exist_ok=True)
                    if not mesh.save(mesh_path):
                        pass
            except Exception:
                pass
        return None, _record
    except Exception:
        return None, lambda _content: None


def _vam_rust_wrap(prompt_class: str, payload: str):
    """Opt-in (YP_VAM_WRAP=1) Two-Oracle VAM shortcut for rust_patch.
    Hit requires >=0.98 exemplar cosine AND jailed `rustc --test` re-verification (living_wrap.verify_rust).
    Writes admitted ONLY when jailed `rustc --test` passes (failed generations never grow mass)."""
    if os.environ.get("YP_VAM_WRAP", "0") != "1" or prompt_class != "rust_patch":
        return None, lambda _content: None
    if os.environ.get("YP_VAM_RUST_WRAP", "1") != "1":
        return None, lambda _content: None
    try:
        import sys as _sys
        from pathlib import Path as _Path
        hlns = _Path("/root/yp_mind_train/hlns")
        if str(hlns) not in _sys.path:
            _sys.path.insert(0, str(hlns))
        from yp_columns import LivingMesh, text_vector, EXTERNAL_COMPILER_TEST
        from living_wrap import verify_rust, RUST_SYSTEM
        import re as _re
        rustc_bin = "/root/.cargo/bin/rustc" if _Path("/root/.cargo/bin/rustc").exists() else "rustc"
        def _blocks_to_rust(txt: str) -> str:
            blocks = _re.findall(r'(?ms)^(?:REPLACE_FN:\s*[A-Za-z0-9_:<>]+|APPEND_CODE:[^\n]*)\s*\n```(?:rust|rs)?\s*\n(.*?)\n```', txt)
            return chr(10).join(blocks) if blocks else txt

        mesh_path = hlns / "mesh_state" / "server_rust.ypc"
        if mesh_path.exists():
            mesh = LivingMesh.load(mesh_path)
        else:
            seed_p = hlns / "linux_out.ypc"
            mesh = LivingMesh.load(seed_p) if seed_p.exists() else LivingMesh(base=64)
        cols = {c["name"]: c["id"] for c in mesh.stats().get("columns", [])}
        cid = cols.get("rust_kernels")
        if cid is None:
            cid = mesh.add_column("rust_kernels", "rust", centroid_text="std-only rust numerical kernel pub fn cfg test widened integer simd")
        vec = text_vector(payload[:1200])
        dec = mesh.route(payload[:1200], energy=0.85, vec=vec, target_col=cid)
        exs = dec.get("exemplars") or []
        scratch = _Path("/root/yp_mind_train/run3/scratch_vam")
        scratch.mkdir(parents=True, exist_ok=True)
        if dec.get("shortcut_allowed") and exs and dec.get("top_exemplar_score", 0.0) >= 0.98:
            cand = exs[0].get("payload", "")
            if cand.strip().startswith("REPLACE_FN:") or cand.strip().startswith("APPEND_CODE:"):
                ok_v, _, _ = verify_rust(_blocks_to_rust(cand), scratch, rustc_bin=rustc_bin)
                if ok_v:
                    return cand, lambda _content: None
        def _record(content: str):
            try:
                if not (content.strip().startswith("REPLACE_FN:") or content.strip().startswith("APPEND_CODE:")):
                    return
                ok_v, _, _ = verify_rust(_blocks_to_rust(content), scratch, rustc_bin=rustc_bin)
                if ok_v:
                    mesh.record_outcome(cid, payload[:1200], content, "RUSTC_TEST_VERIFIED",
                                        True, EXTERNAL_COMPILER_TEST, vec=vec)
                    mesh_path.parent.mkdir(parents=True, exist_ok=True)
                    mesh.save(mesh_path)
            except Exception:
                pass
        return None, _record
    except Exception:
        return None, lambda _content: None


def consult(prompt_class: str, payload: str) -> str:
    if prompt_class not in MODELS:
        raise ValueError(f"unknown prompt_class {prompt_class!r}; allowed: {sorted(MODELS)}")
    payload = _privacy_gate(payload)
    _vam_cached, _vam_record = _vam_plan_wrap(prompt_class, payload)
    if _vam_cached is None and prompt_class == "rust_patch":
        _vam_cached, _vam_record = _vam_rust_wrap(prompt_class, payload)
    if _vam_cached is not None:
        _log_usage(prompt_class, "vam/yp-columns-reflex", "local", {}, 0.0, escalated=False)
        return _vam_cached
    # 1. Local-first for high-volume classes — works even when the cloud daily/monthly cap is hit!
    if LOCAL_ENABLED and prompt_class in LOCAL_FIRST_CLASSES and _local_healthy():
        local_text = _try_local(prompt_class, payload)
        if local_text is not None:
            _vam_record(local_text)
            return local_text
    # 2. Cloud path (Judge/Reviewer always lands here; local misses/failures escalate here)
    day_used = _day_tokens()
    if day_used >= DAILY_TOKEN_CAP:
        raise SystemExit(
            f"LLM DAILY TOKEN CEILING REACHED ({day_used}/{DAILY_TOKEN_CAP}) — brain halted loudly until tomorrow. "
            "Raise LLM_DAILY_TOKEN_CAP only on the user\'s word."
        )
    used = _month_tokens()
    if used >= MONTHLY_TOKEN_CAP:
        raise SystemExit(
            f"LLM MONTHLY TOKEN CEILING REACHED ({used}/{MONTHLY_TOKEN_CAP}) — brain halted loudly. "
            "Raise LLM_MONTHLY_TOKEN_CAP only on the user's word."
        )
    body = json.dumps({
        "model": MODELS[prompt_class],
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPTS[prompt_class]},
            {"role": "user", "content": payload},
        ],
        "max_tokens": MAX_TOKENS[prompt_class],
        "temperature": 0.2,
        **EXTRA_BODY.get(prompt_class, {}),
    }).encode()
    last_err = None
    for attempt in (1, 2, 3):
        t0 = time.monotonic()
        try:
            req = urllib.request.Request(
                API_URL, data=body,
                headers={"Content-Type": "application/json",
                         "Authorization": "Bearer " + _load_key()})
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read())
            _lat = time.monotonic() - t0
            _log_usage(prompt_class, MODELS[prompt_class], "cloud", data.get("usage", {}), _lat)
            _blanket_observe(prompt_class, payload, "cloud", _lat, True, escalated=False)
            _content = data["choices"][0]["message"]["content"]
            _vam_record(_content)
            return _content
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, json.JSONDecodeError) as e:
            last_err = e
            if attempt < 3:
                time.sleep(20 * attempt)
    raise RuntimeError(f"llm_consult {prompt_class} failed after 3 attempts: {last_err}")
