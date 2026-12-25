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
import contextlib
import fcntl
import hashlib
import json
import logging
import os
import re
import time
import urllib.parse
import urllib.request
import urllib.error
from pathlib import Path

BASE_DIR = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
KEY_FILE = Path("/root/.alfred_secrets/siliconflow")
TOKEN_LOG = BASE_DIR / "logs" / "llm_consult_tokens.jsonl"
API_URL = "https://api.siliconflow.com/v1/chat/completions"
logger = logging.getLogger("yp.autonomic.llm_consult")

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
              "mechanism_judge": 3000, "rust_patch": 16000, "scientist_plan": 2500, "ping": 8}
# DeepSeek-V4 reasons by default; disable thinking for strict-JSON / unified-diff outputs
EXTRA_BODY = {"mechanism_extract": {"enable_thinking": False},
              "mechanism_judge": {"enable_thinking": False},
              "rust_patch": {"enable_thinking": False},
              "scientist_plan": {"enable_thinking": False}}

# 2026-12-22 Marc "use my kimi api key" (SiliconFlow 402, no credit): Kimi Code OAuth provider.
KIMI_CRED_PATH = os.environ.get("YP_KIMI_CRED", "/root/.kimi-code/credentials/kimi-code.json")
KIMI_CLIENT_ID = "17e5f671-d194-4dfb-9706-5516cb48c098"
def _kimi_fresh_token() -> str:
    c = json.load(open(KIMI_CRED_PATH))
    if float(c.get("expires_at", 0)) < time.time() + 120:
        req = urllib.request.Request(
            "https://auth.kimi.com/api/oauth/token",
            data=urllib.parse.urlencode({
                "client_id": KIMI_CLIENT_ID,
                "grant_type": "refresh_token",
                "refresh_token": c["refresh_token"],
            }).encode(),
            headers={"Content-Type": "application/x-www-form-urlencoded"})
        with urllib.request.urlopen(req, timeout=60) as r:
            nd = json.loads(r.read().decode())
        c.update({"access_token": nd["access_token"],
                  "refresh_token": nd.get("refresh_token") or c["refresh_token"],
                  "expires_at": time.time() + float(nd.get("expires_in", 900))})
        tmp = KIMI_CRED_PATH + ".tmp"
        json.dump(c, open(tmp, "w"))
        os.replace(tmp, KIMI_CRED_PATH)
    return c["access_token"]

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
# 2026-12-18: live :8088 serves run3c_fused_q4_k_m.gguf (was mislabeled Qwen2.5-Coder-7B).
LOCAL_MODEL_NAME = os.environ.get("YP_LOCAL_MODEL_NAME", "local/run3c-fused-q4km")
LOCAL_PROPS_URL = LOCAL_API_URL.replace("/v1/chat/completions", "/props")
_PROPS_CACHE = {"ts": 0.0, "n_ctx": 8192}
LOCAL_ENABLED = os.environ.get("YP_LOCAL_LLM", "1") == "1"
LOCAL_FIRST_CLASSES = {"mechanism_extract", "gap_analysis", "ping", "scientist_plan", "rust_patch"}
_LOCAL_MAX_OUT = {"ping": 16, "gap_analysis": 140, "mechanism_extract": 1200, "scientist_plan": 500, "rust_patch": 2500}
_HEALTH_CACHE = {"ts": 0.0, "ok": False}


_TOKEN_ROLLUP = {"key": None, "vals": {}}


def _token_rollup() -> dict:
    """Single pass over TOKEN_LOG, cached by (mtime_ns, size). O(1) on repeat cap checks."""
    try:
        st = TOKEN_LOG.stat()
        key = (st.st_mtime_ns, st.st_size)
    except OSError:
        return {}
    if _TOKEN_ROLLUP["key"] == key:
        return _TOKEN_ROLLUP["vals"]
    day_p = time.strftime("%Y-%m-%d")
    mon_p = time.strftime("%Y-%m")
    vals = {"day_cloud": 0, "mon_cloud": 0, "day_local": 0, "mon_local": 0}
    try:
        with TOKEN_LOG.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                try:
                    rec = json.loads(line)
                    ts = rec.get("ts", "")
                    in_day = ts.startswith(day_p)
                    in_mon = ts.startswith(mon_p)
                    if not in_mon:
                        continue
                    prov = rec.get("provider") or "cloud"
                    tok = int(rec.get("total_tokens", 0) or 0)
                    if prov == "local":
                        vals["mon_local"] += tok
                        if in_day:
                            vals["day_local"] += tok
                    elif prov in ("cloud", "siliconflow"):
                        vals["mon_cloud"] += tok
                        if in_day:
                            vals["day_cloud"] += tok
                except Exception:
                    continue
    except OSError:
        return vals
    _TOKEN_ROLLUP["key"] = key
    _TOKEN_ROLLUP["vals"] = vals
    return vals


def _sum_tokens(since_prefix: str, local: bool) -> int:
    """SiliconFlow tokens (local=False) or local :8088 tokens (local=True).

    2026-12-18 user ruling: OpenRouter (openrouter_free / openrouter_paid) is UNCAPPED by
    SiliconFlow's 2M/day & 10M/month token ceilings. SiliconFlow stays capped; OpenRouter is
    governed by its own $0.25 credit floor + 429/402 model rotation.
    """
    roll = _token_rollup()
    if roll and since_prefix in (time.strftime("%Y-%m-%d"), time.strftime("%Y-%m")):
        is_day = len(since_prefix) == 10
        if local:
            return roll["day_local" if is_day else "mon_local"]
        return roll["day_cloud" if is_day else "mon_cloud"]
    if not TOKEN_LOG.exists():
        return 0
    total = 0
    for line in TOKEN_LOG.read_text().splitlines():
        try:
            rec = json.loads(line)
            if not rec.get("ts", "").startswith(since_prefix):
                continue
            prov = rec.get("provider") or "cloud"  # legacy rows without provider = SiliconFlow
            if local:
                if prov == "local":
                    total += int(rec.get("total_tokens", 0) or 0)
            elif prov in ("cloud", "siliconflow"):
                total += int(rec.get("total_tokens", 0) or 0)
        except Exception:
            continue
    return total


def _month_tokens() -> int:
    """SILICONFLOW cloud tokens this month (local + OpenRouter never consume this cap)."""
    return _sum_tokens(time.strftime("%Y-%m"), local=False)


def _day_tokens() -> int:
    """SILICONFLOW cloud tokens today (local + OpenRouter never consume this cap)."""
    return _sum_tokens(time.strftime("%Y-%m-%d"), local=False)


def _day_local_tokens() -> int:
    return _sum_tokens(time.strftime("%Y-%m-%d"), local=True)


def _month_local_tokens() -> int:
    return _sum_tokens(time.strftime("%Y-%m"), local=True)


def _log_usage(prompt_class: str, model: str, provider: str, usage: dict, latency_s: float, escalated: bool = False, extra: dict = None):
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "class": prompt_class,
           "model": model, "provider": provider,
           "prompt_tokens": int(usage.get("prompt_tokens", 0) or 0),
           "completion_tokens": int(usage.get("completion_tokens", 0) or 0),
           "total_tokens": int(usage.get("total_tokens", 0) or 0),
           "latency_s": round(latency_s, 2)}
    if escalated:
        rec["escalated_to_cloud"] = True
    if extra:
        rec.update(extra)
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


def _local_n_ctx() -> int:
    now = time.monotonic()
    if now - _PROPS_CACHE["ts"] < 60.0:
        return _PROPS_CACHE["n_ctx"]
    try:
        with urllib.request.urlopen(LOCAL_PROPS_URL, timeout=1.5) as r:
            props = json.loads(r.read())
        n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx") or 8192)
    except Exception:
        n_ctx = 8192
    _PROPS_CACHE.update({"ts": now, "n_ctx": n_ctx})
    return n_ctx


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
    # Pre-flight context-fit guard (2026-12-18): 14k-token rust_patch prompts into an 8k server
    # previously burned a queue slot and always HTTP-400'd. Skip immediately when over budget.
    est_prompt_toks = (len(SYSTEM_PROMPTS[prompt_class]) + len(payload)) // 3 + 32
    _ha_comp = None  # [hybrid-auto-wired v1]
    if est_prompt_toks + max_out + 64 > _local_n_ctx():
        try:
            from yp_autonomic import hybrid_auto as _ha
            _new_payload, _ha_comp = _ha.compress_for_context(
                prompt_class, payload, SYSTEM_PROMPTS[prompt_class], max_out, _local_n_ctx())
            if _ha_comp.get("applied") and _ha_comp.get("fits_local"):
                payload = _new_payload
                body_dict["messages"][1]["content"] = payload
                est_prompt_toks = (len(SYSTEM_PROMPTS[prompt_class]) + len(payload)) // 3 + 32
        except Exception:
            pass
    if est_prompt_toks + max_out + 64 > _local_n_ctx():
        _log_usage(prompt_class, LOCAL_MODEL_NAME, "local", {"prompt_tokens": est_prompt_toks},
                   time.monotonic() - t0, escalated=True,
                   extra={"skip_reason": "ctx_overflow", "n_ctx": _local_n_ctx(), "max_out": max_out,
                          "ha_compress": _ha_comp})
        return None
    body = json.dumps(body_dict).encode()
    timeout_s = 240 if prompt_class == "gap_analysis" else 900
    try:
        req = urllib.request.Request(LOCAL_API_URL, data=body, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read())
        choice = data["choices"][0]
        content = choice["message"]["content"]
        finish = choice.get("finish_reason")
        truncated = finish == "length"
        usable = (not truncated) and _local_output_usable(prompt_class, content)
        _lat = time.monotonic() - t0
        tim = data.get("timings") or {}
        extra = {
            "finish_reason": finish, "truncated": truncated,
            "cache_n": tim.get("cache_n"), "draft_n": tim.get("draft_n"),
            "draft_n_accepted": tim.get("draft_n_accepted"),
            "prompt_per_second": tim.get("prompt_per_second"),
            "predicted_per_second": tim.get("predicted_per_second"),
        }
        _log_usage(prompt_class, LOCAL_MODEL_NAME, "local", data.get("usage", {}),
                   _lat, escalated=not usable, extra=extra)
        _cs_observe_local(prompt_class, payload, data.get("usage", {}), tim, truncated)
        try:  # [hybrid-auto-wired v1]
            from yp_autonomic import hybrid_auto as _ha
            if int(tim.get("draft_n") or 0) > 0:
                _ha.record_step_timing(
                    1000.0 / max(0.1, float(tim.get("predicted_per_second") or 2.5)),
                    "ngram" if "ngram" in str(data.get("spec_type", "ngram")) else "draft_0.5B",
                    int(tim.get("draft_n") or 0), int(tim.get("draft_n_accepted") or 0),
                    float(tim.get("predicted_per_token_ms") or 0.0) * max(1, int(tim.get("draft_n") or 1)),
                    prompt_class)
        except Exception:
            pass
        _blanket_observe(prompt_class, payload, "local", _lat, usable, escalated=not usable)
        return content if usable else None
    except Exception as _le:
        _lat = time.monotonic() - t0
        _log_usage(prompt_class, LOCAL_MODEL_NAME, "local", {}, _lat, escalated=True,
                   extra={"error": type(_le).__name__})
        _blanket_observe(prompt_class, payload, "local", _lat, False, escalated=True)
        _HEALTH_CACHE["ok"] = False
        return None



def _cs_observe_local(prompt_class: str, payload: str, usage: dict, tim: dict, truncated: bool):
    """Feed the Living Cheatsheet read/write trace + online speculation controller (fail-open)."""
    try:
        from yp_autonomic.living_cheatsheet import get_cheatsheet, sha256_text
        cs = get_cheatsheet()
        dn = int(tim.get("draft_n") or 0)
        da = int(tim.get("draft_n_accepted") or 0)
        pp = float(tim.get("prompt_per_second") or 0.0)
        tg = float(tim.get("predicted_per_second") or 0.0)
        cs.trace({
            "kind": "local_write", "class": prompt_class, "prompt_sha": sha256_text(payload)[:16],
            "prompt_tokens": usage.get("prompt_tokens", 0), "cache_n": tim.get("cache_n", 0),
            "pp_tps": round(pp, 2), "tg_tps": round(tg, 2), "draft_n": dn, "draft_accepted": da,
            "truncated": truncated,
        })
        if dn > 0 and tg > 0:
            # Baseline single-token decode t/s ~= predicted_per_second / (1 + accepted/draft) * accept-adjusted;
            # record raw accepted ratio and measured t/s against non-spec baseline (YP_BASELINE_TPS, default 2.5).
            base_tps = float(os.environ.get("YP_BASELINE_TPS", "2.5"))
            cs.record_speculation(prompt_class, dn, da, base_tps, tg)
    except Exception:
        pass


@contextlib.contextmanager
def _file_lock(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock_p = path.with_suffix(path.suffix + ".lock")
    with lock_p.open("w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lf.fileno(), fcntl.LOCK_UN)


def _cs_verify_rust_cached(cand: str, verify_fn) -> bool:
    """Skip recompiling identical Rust on repeat hits; still run jailed rustc on unseen code."""
    try:
        from yp_autonomic.living_cheatsheet import get_cheatsheet, sha256_text
        cs = get_cheatsheet()
        c_sha = sha256_text(cand)
        e = cs.spans.peek(f"rust_compile:{c_sha}")
        if e is not None and e.get("tier") == "verified":
            cs.spans.get(f"rust_compile:{c_sha}")
            return True
        ok = bool(verify_fn(cand))
        if ok:
            cs.spans.put(f"rust_compile:{c_sha}", {"sha": c_sha}, importance=5, tier="verified")
        return ok
    except Exception:
        return bool(verify_fn(cand))


def _vam_wrap(prompt_class: str, payload: str):
    """Unified Two-Oracle VAM + Living Cheatsheet hook (plans + rust_patch).

    READ: (1) exact full-SHA256 verified cheatsheet hit -> instant return (no rustc recompile).
          (2) LivingMesh semantic route >=0.98 + full-prompt SHA certificate match + verifier pass.
    WRITE: schema/jailed-rustc pass -> candidate in cheatsheet + exemplar in LivingMesh.
           Downstream campaign/sealed verdicts (record_cheatsheet_verdict) promote or inhibit.
    Enterprise: cross-process flock, periodic mesh.tick(), full-prompt SHA anti-collision,
    miss/reject telemetry, fail-open.
    """
    noop = lambda _content, _provider="unknown": None
    if os.environ.get("YP_VAM_WRAP", "0") != "1":
        return None, noop
    if prompt_class not in ("scientist_plan", "rust_patch"):
        return None, noop
    if prompt_class == "rust_patch" and os.environ.get("YP_VAM_RUST_WRAP", "1") != "1":
        return None, noop
    t0 = time.monotonic()
    try:
        import sys as _sys
        from yp_autonomic.living_cheatsheet import get_cheatsheet, sha256_text
        hlns = Path(os.environ.get("YP_HLNS_DIR", "/root/yp_mind_train/hlns"))
        if str(hlns) not in _sys.path:
            _sys.path.insert(0, str(hlns))
        from yp_columns import LivingMesh, text_vector, EXTERNAL_SCHEMA, EXTERNAL_COMPILER_TEST
        from living_wrap import verify_plan, verify_rust
        import re as _re

        cs = get_cheatsheet()
        p_sha = sha256_text(payload)
        rustc_bin = "/root/.cargo/bin/rustc" if Path("/root/.cargo/bin/rustc").exists() else "rustc"
        scratch = Path(os.environ.get("YP_VAM_SCRATCH", "/root/yp_mind_train/run3/scratch_vam"))
        scratch.mkdir(parents=True, exist_ok=True)

        def _blocks_to_rust(txt: str) -> str:
            blocks = _re.findall(r'(?ms)^(?:REPLACE_FN:\s*[A-Za-z0-9_:<>]+|APPEND_CODE:[^\n]*)\s*\n```(?:rust|rs)?\s*\n(.*?)\n```', txt)
            return chr(10).join(blocks) if blocks else txt

        def _verify_plan_fast(txt: str) -> bool:
            return bool(verify_plan(txt)[0])

        def _verify_rust_full(txt: str) -> bool:
            ok_v, _, _ = verify_rust(_blocks_to_rust(txt), scratch, rustc_bin=rustc_bin)
            return bool(ok_v)

        def _verify_hit(txt: str) -> bool:
            if prompt_class == "scientist_plan":
                return _verify_plan_fast(txt)
            return _cs_verify_rust_cached(txt, _verify_rust_full)

        # (1) Living Cheatsheet exact-SHA verified shortcut (cross-session, locked, merged).
        exact_hit = cs.lookup(prompt_class, payload, verify_fn=_verify_hit)
        if exact_hit is not None:
            cs.trace({"kind": "cheatsheet_hit", "class": prompt_class, "tier": "exact_sha",
                      "latency_ms": round((time.monotonic() - t0) * 1000, 3)})
            return exact_hit, noop

        # (2) LivingMesh route under cross-process flock.
        mesh_path = hlns / "mesh_state" / ("server_plans.ypc" if prompt_class == "scientist_plan" else "server_rust.ypc")
        col_name = "scientist_plans" if prompt_class == "scientist_plan" else "rust_kernels"
        proof = EXTERNAL_SCHEMA if prompt_class == "scientist_plan" else EXTERNAL_COMPILER_TEST
        verify_fn = _verify_plan_fast if prompt_class == "scientist_plan" else _verify_rust_full
        vec_input = payload[:4000]
        vec = text_vector(vec_input)

        with _file_lock(mesh_path):
            if mesh_path.exists():
                mesh = LivingMesh.load(mesh_path)
            elif prompt_class == "rust_patch" and (hlns / "linux_out.ypc").exists():
                mesh = LivingMesh.load(hlns / "linux_out.ypc")
            else:
                mesh = LivingMesh(base=64)
            cols = {c["name"]: c["id"] for c in mesh.stats().get("columns", [])}
            cid = cols.get(col_name)
            if cid is None:
                seed_txt = ("scientist plan strict 9 key JSON lane target_files primary_ef rust ann vector search"
                            if prompt_class == "scientist_plan" else
                            "std-only rust numerical kernel pub fn cfg test widened integer simd")
                cid = mesh.add_column(col_name, "planning" if prompt_class == "scientist_plan" else "rust",
                                      centroid_text=seed_txt)
            dec = mesh.route(vec_input, energy=0.85, vec=vec, target_col=cid)
            exs = dec.get("exemplars") or []
            if prompt_class == "scientist_plan":  # [hybrid-auto-wired v1]
                try:
                    from yp_autonomic import hybrid_auto as _ha
                    _ha_hit, _ha_why = _ha.conformal_plan_lookup(prompt_class, payload, dec, verify_plan)
                    if _ha_hit is not None:
                        cs.trace({"kind": "cheatsheet_hit", "class": prompt_class, "tier": "conformal_plan",
                                  "reason": _ha_why, "latency_ms": round((time.monotonic() - t0) * 1000, 3)})
                        return _ha_hit, noop
                except Exception:
                    pass
            reason = "pulse_died" if dec.get("pulse_died") else (
                "inhibited" if dec.get("inhibited") else (
                    "low_score" if dec.get("top_exemplar_score", 0.0) < 0.98 else "no_shortcut"))
            if dec.get("shortcut_allowed") and exs and dec.get("top_exemplar_score", 0.0) >= 0.98:
                top = exs[0]
                cand = top.get("payload", "")
                cert = str(top.get("certificate", ""))
                # Anti-collision law: legacy prefix-only exemplars (no SHA certificate) must NOT
                # shortcut a different prompt that merely shares the first 1,200 chars.
                if f"sha256={p_sha}" in cert:
                    if verify_hit(cand):
                        cs.record_verdict(prompt_class, payload, cand, "SEALED_PASS", reason="vam_hit")
                        cs.trace({"kind": "cheatsheet_hit", "class": prompt_class, "tier": "vam_mesh",
                                  "latency_ms": round((time.monotonic() - t0) * 1000, 3)})
                        return cand, noop
                    try:
                        mesh.inhibit_exemplar(cid, top["pap_hex"]) if isinstance(top.get("pap_hex"), str) else None
                    except Exception:
                        pass
                    reason = "verify_failed_inhibited"
                else:
                    reason = "sha_mismatch_semantic_only"

        def _record(content: str, _provider: str = "unknown"):
            if not content:
                return
            _remember_generation(prompt_class, payload, content)
            try:
                if not verify_hit(content):
                    cs.trace({"kind": "cheatsheet_write_reject", "class": prompt_class, "reason": "verify_failed"})
                    return
                # Stage-1 admission: candidate (or verified exact-SHA draft whose downstream gates still run).
                cs.record_candidate(prompt_class, payload, content, source=_provider)
                with _file_lock(mesh_path):
                    m2 = LivingMesh.load(mesh_path) if mesh_path.exists() else mesh
                    m2.tick()  # keep metabolic clock advancing (was frozen at 0)
                    cert = ("SCHEMA_9KEY_VERIFIED" if prompt_class == "scientist_plan" else "RUSTC_TEST_VERIFIED") + f" sha256={p_sha}"
                    m2.record_outcome(cid, vec_input, vec, content, cert, True, proof, vec=vec)
                    mesh_path.parent.mkdir(parents=True, exist_ok=True)
                    m2.save(mesh_path)
                cs.trace({"kind": "cheatsheet_write", "class": prompt_class, "provider": _provider,
                          "response_sha": sha256_text(content)[:16]})
            except Exception as _rexc:
                cs.trace({"kind": "cheatsheet_write_error", "class": prompt_class, "err": repr(_rexc)[:160]})

        cs.trace({"kind": "cheatsheet_miss", "class": prompt_class, "reason": reason,
                  "latency_ms": round((time.monotonic() - t0) * 1000, 3)})
        return None, _record
    except Exception:
        return None, noop


_RECENT_BY_CLASS = {}
_BY_RESP_SHA = {}


def _remember_generation(prompt_class: str, payload: str, response: str) -> None:
    if not response:
        return
    from collections import deque
    q = _RECENT_BY_CLASS.setdefault(prompt_class, deque(maxlen=8))
    q.append((payload, response))
    _BY_RESP_SHA[hashlib.sha256(response.encode("utf-8", errors="replace")).hexdigest()] = (prompt_class, payload, response)
    if len(_BY_RESP_SHA) > 128:
        for k in list(_BY_RESP_SHA)[:32]:
            _BY_RESP_SHA.pop(k, None)


def record_response_verdict(prompt_class: str, response: str, verdict: str,
                            reason: str = "", error_sig: str = "") -> None:
    """Resolve original prompt by exact response SHA (or latest in-class) and feed verdict back."""
    try:
        if not response:
            return
        hit = _BY_RESP_SHA.get(hashlib.sha256(response.encode("utf-8", errors="replace")).hexdigest())
        if hit is None:
            q = _RECENT_BY_CLASS.get(prompt_class)
            hit = (prompt_class, q[-1][0], response) if q else None
        if hit is not None:
            record_cheatsheet_verdict(hit[0], hit[1], response, verdict, reason=reason, error_sig=error_sig)
    except Exception:
        pass


def record_cheatsheet_verdict(prompt_class: str, payload: str, response: str,
                              verdict: str, reason: str = "", error_sig: str = "") -> None:
    """Public write-back API for rust_sandbox / research_campaign (fail-open)."""
    try:
        from yp_autonomic.living_cheatsheet import get_cheatsheet
        cs = get_cheatsheet()
        cs.record_verdict(prompt_class, payload, response, verdict, reason=reason, error_sig=error_sig)
        if str(verdict).upper() in ("FAIL", "NO-GAIN", "REJECT", "BENCH-FAILED"):  # [hybrid-auto-wired v1]
            try:
                from yp_autonomic import hybrid_auto as _ha
                _ha.record_conformal_negative_for(prompt_class, payload)
            except Exception:
                pass
        if str(verdict).upper() in ("FAIL", "NO-GAIN", "REJECT", "BENCH-FAILED") and os.environ.get("YP_VAM_WRAP", "0") == "1":
            # Also inhibit the poisoned exemplar inside LivingMesh so it stops shortcutting.
            hlns = Path(os.environ.get("YP_HLNS_DIR", "/root/yp_mind_train/hlns"))
            import sys as _sys
            if str(hlns) not in _sys.path:
                _sys.path.insert(0, str(hlns))
            from yp_columns import LivingMesh
            p_sha = hashlib.sha256(payload.encode("utf-8", errors="replace")).hexdigest()
            for fname, col_name in (("server_rust.ypc", "rust_kernels"), ("server_plans.ypc", "scientist_plans")):
                mp = hlns / "mesh_state" / fname
                if not mp.exists():
                    continue
                try:
                    with _file_lock(mp):
                        m = LivingMesh.load(mp)
                        cid = next((c["id"] for c in m.stats().get("columns", []) if c["name"] == col_name), None)
                        if cid is None:
                            continue
                        from yp_columns import text_pap
                        # Direct exact-PAP inhibition (never rely on top-N burst list truncation).
                        m.inhibit_exemplar(cid, text_pap(payload[:4000]).hex())
                        m.save(mp)
                except Exception:
                    continue
    except Exception:
        pass


# ===================== OpenRouter rotation + failover (2026-12-17, user word) =====================
OPENROUTER_KEY_FILE = Path("/root/.alfred_secrets/openrouter")
OPENROUTER_API_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_MODELS_URL = "https://openrouter.ai/api/v1/models"
OPENROUTER_KEYINFO_URL = "https://openrouter.ai/api/v1/auth/key"
OR_STATE_FILE = BASE_DIR / "data" / "openrouter_router_state.json"
OR_MODELS_CACHE = BASE_DIR / "data" / "openrouter_models_cache.json"
OR_ALERT_FILE = BASE_DIR / "data" / "openrouter_alert_state.json"
OR_MIN_CREDIT_USD = float(os.environ.get("YP_OPENROUTER_MIN_CREDIT_USD", "0.25"))
OR_FREE_DAILY_CAP = int(os.environ.get("YP_OPENROUTER_FREE_DAILY_CAP", "48"))
OR_TIMEOUT_S = float(os.environ.get("YP_OPENROUTER_TIMEOUT_S", "150"))

_OR_FREE_PREFERRED = [
    "google/gemma-4-31b-it:free",
    "google/gemma-4-26b-a4b-it:free",
    "nvidia/nemotron-3.5-lightning:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "z-ai/glm-5.3:free",
    "recursive/flint-v1.1:free",
    "nvidia/nemotron-3.5-super-vl:free",
    "~z-ai/glm-latest:free",
    "~recursive/flint-latest:free",
    "scaledown/toolcall:free",
    "scaledown/toolcall-fast:free",
]
_OR_PAID_PREFERRED = [
    "deepseek/deepseek-v4.1-flash-1017",
    "deepseek/deepseek-v4-flash",
    "z-ai/glm-5.3-flash",
    "qwen/qwen3.7-flash",
    "openai/gpt-oss-120b",
    "deepseek/deepseek-v4.1-flash",
]
_OR_PAID_CODER = [
    "qwen/qwen3-coder-next",
    "deepseek/deepseek-v3.2",
    "qwen/qwen3-coder-30b-a3b-instruct",
]
_OR_KEYINFO_CACHE = {"ts": 0.0, "info": None}


def _or_load_key() -> str:
    if not OPENROUTER_KEY_FILE.exists():
        return ""
    txt = OPENROUTER_KEY_FILE.read_text().strip()
    if "=" in txt:
        return txt.split("=", 1)[1].strip().split()[0].strip("\"'")
    return txt.split()[0].strip("\"'")


def _or_state_update(fn):
    """Atomic read-modify-write under flock so concurrent camp/brain/agent processes share cooldowns."""
    import fcntl
    OR_STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    lock_path = OR_STATE_FILE.with_suffix(".lock")
    with open(lock_path, "w") as lf:
        fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
        try:
            st = json.loads(OR_STATE_FILE.read_text()) if OR_STATE_FILE.exists() else {}
        except Exception:
            st = {}
        st.setdefault("rr", 0)
        st.setdefault("cooldowns", {})
        st.setdefault("free_day", "")
        st.setdefault("free_count", 0)
        out = fn(st)
        if out is None:
            out = st
        assert isinstance(out, dict), "_or_state_update fn must return a dict"
        tmp = OR_STATE_FILE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1))
        os.replace(tmp, OR_STATE_FILE)
        return out


def _or_state_read(fn):
    """Pure read of router state (never writes the state file)."""
    if not OR_STATE_FILE.exists():
        return fn({"rr": 0, "cooldowns": {}, "free_day": "", "free_count": 0})
    try:
        st = json.loads(OR_STATE_FILE.read_text())
        if not isinstance(st, dict):
            st = {}
    except Exception:
        st = {}
    st.setdefault("rr", 0)
    st.setdefault("cooldowns", {})
    st.setdefault("free_day", "")
    st.setdefault("free_count", 0)
    return fn(st)


def _or_key_info() -> dict:
    now = time.monotonic()
    if _OR_KEYINFO_CACHE["info"] is not None and now - _OR_KEYINFO_CACHE["ts"] < 300:
        return _OR_KEYINFO_CACHE["info"]
    info = {"ok": False, "limit_remaining": None, "is_free_tier": False}
    try:
        req = urllib.request.Request(
            OPENROUTER_KEYINFO_URL,
            headers={"Authorization": "Bearer " + _or_load_key()},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            d = json.loads(r.read()).get("data", {})
        lr = d.get("limit_remaining", None)
        info = {
            "ok": True,
            "limit_remaining": float(lr) if lr is not None else None,
            "is_free_tier": bool(d.get("is_free_tier", False)),
        }
    except Exception:
        pass
    _OR_KEYINFO_CACHE.update({"ts": now, "info": info})
    return info


def _or_catalog() -> list:
    now = time.time()
    cached = None
    if OR_MODELS_CACHE.exists():
        try:
            cached = json.loads(OR_MODELS_CACHE.read_text())
            if now - float(cached.get("ts", 0)) < 6 * 3600:
                return cached.get("models", [])
        except Exception:
            cached = None
    try:
        req = urllib.request.Request(OPENROUTER_MODELS_URL, headers={"User-Agent": "yp-llm-consult/1.0"})
        with urllib.request.urlopen(req, timeout=8) as r:
            models = json.loads(r.read()).get("data", [])
        tmp = OR_MODELS_CACHE.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"ts": now, "models": models}))
        os.replace(tmp, OR_MODELS_CACHE)
        return models
    except Exception:
        if cached:
            return cached.get("models", [])
        return []


def _or_alert_once(kind: str, title: str, body: str):
    today = time.strftime("%Y-%m-%d")
    try:
        st = json.loads(OR_ALERT_FILE.read_text()) if OR_ALERT_FILE.exists() else {}
    except Exception:
        st = {}
    if st.get(kind) == today:
        return
    st[kind] = today
    try:
        OR_ALERT_FILE.parent.mkdir(parents=True, exist_ok=True)
        OR_ALERT_FILE.write_text(json.dumps(st))
        import subprocess as _sp
        _sp.Popen(["/root/yp_notify.sh", title, body],
                  stdout=_sp.DEVNULL, stderr=_sp.DEVNULL, start_new_session=True)
    except Exception:
        pass


def _or_candidate_models(prompt_class: str) -> list:
    """Return ordered [(model_id, is_free), ...]: rotated healthy free lane + rotated healthy paid lane."""
    now = time.time()
    today_utc = time.strftime("%Y-%m-%d", time.gmtime(now))
    info = _or_key_info()
    cat = _or_catalog()
    by_id = {m.get("id"): m for m in cat if isinstance(m, dict)}

    free_ids = []
    if by_id:
        for mid, m in by_id.items():
            if not mid.endswith(":free") or ":batch" in mid or ":tee" in mid:
                continue
            mod = str((m.get("architecture") or {}).get("modality", "text->text"))
            if int(m.get("context_length", 0) or 0) >= 65536 and mod.startswith("text"):
                free_ids.append(mid)
    else:
        free_ids = list(_OR_FREE_PREFERRED)

    def _free_rank(mid):
        return (_OR_FREE_PREFERRED.index(mid) if mid in _OR_FREE_PREFERRED else 999,
                -int((by_id.get(mid) or {}).get("context_length", 0) or 0))
    free_ids.sort(key=_free_rank)

    paid_pref = list(_OR_PAID_PREFERRED)
    if prompt_class in ("rust_patch", "mutation_design"):
        paid_pref = list(_OR_PAID_CODER) + paid_pref
    paid_ids = []
    for mid in paid_pref:
        if by_id and mid not in by_id:
            continue
        if by_id:
            try:
                pi = float((by_id[mid].get("pricing") or {}).get("prompt", 1)) * 1e6
            except Exception:
                continue
            if pi <= 0 or pi > 0.35:
                continue
        paid_ids.append(mid)

    def _rot(items, n):
        if not items:
            return []
        n %= len(items)
        return items[n:] + items[:n]

    def _read(st):
        cds = st.get("cooldowns", {})
        free_ok = not (info.get("is_free_tier") and st.get("free_day") == today_utc
                       and int(st.get("free_count", 0)) >= OR_FREE_DAILY_CAP)
        lr = info.get("limit_remaining")
        paid_ok = (lr is None) or (lr >= OR_MIN_CREDIT_USD)
        if lr is not None and lr < OR_MIN_CREDIT_USD:
            _or_alert_once("credit_floor", "⚠️ Yellow OpenRouter credit floor reached",
                           f"OpenRouter remaining credit ${lr:.3f} < ${OR_MIN_CREDIT_USD:.2f} floor — paid lane paused; using free/local only.")
        f_healthy = [m for m in free_ids if float(cds.get(m, 0)) <= now] if free_ok else []
        p_healthy = [m for m in paid_ids if float(cds.get(m, 0)) <= now] if paid_ok else []
        rr = int(st.get("rr", 0))
        return ([(m, True) for m in _rot(f_healthy, rr)]
                + [(m, False) for m in _rot(p_healthy, rr)])

    return _or_state_read(_read)


def _try_openrouter(prompt_class: str, payload: str, max_models: int = 4):
    key = _or_load_key()
    if not key:
        return None, "no openrouter key"
    pool = _or_candidate_models(prompt_class)
    if not pool:
        return None, "no healthy openrouter models (cooldowns/caps/credit floor)"
    now = time.time()
    today_utc = time.strftime("%Y-%m-%d", time.gmtime(now))
    last_err = None
    cat_by_id = {m.get("id"): m for m in _or_catalog() if isinstance(m, dict)}
    for model, is_free in pool[:max_models]:
        rmeta = (cat_by_id.get(model) or {}).get("reasoning") or {}
        r_mandatory = bool(rmeta.get("mandatory", False))
        # Reasoning models need headroom so thinking never starves the final answer (content: null).
        max_toks = MAX_TOKENS[prompt_class] + (2048 if (r_mandatory or rmeta.get("default_enabled")) else 0)
        max_toks = min(max_toks, 8192)
        req_obj = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPTS[prompt_class]},
                {"role": "user", "content": payload},
            ],
            "max_tokens": max_toks,
            "temperature": 0.2,
            "usage": {"include": True},
        }
        if not r_mandatory and "reasoning" in ((cat_by_id.get(model) or {}).get("supported_parameters") or []):
            req_obj["reasoning"] = {"enabled": False}
        t0 = time.monotonic()
        try:
            for _param_retry in (0, 1):
                body = json.dumps(req_obj).encode()
                try:
                    req = urllib.request.Request(
                        OPENROUTER_API_URL, data=body,
                        headers={
                            "Content-Type": "application/json",
                            "Authorization": "Bearer " + key,
                            "HTTP-Referer": "https://github.com/Alfredai2025/yellow_phoenix",
                            "X-Title": "YellowPhoenix-Organism",
                        })
                    with urllib.request.urlopen(req, timeout=20 if prompt_class == "ping" else OR_TIMEOUT_S) as resp:
                        data = json.loads(resp.read())
                    msg = data["choices"][0]["message"]
                    raw_c = msg.get("content")
                    if isinstance(raw_c, list):
                        content = "".join(str(p.get("text", "")) for p in raw_c if isinstance(p, dict))
                    else:
                        content = raw_c
                    if not content or not str(content).strip():
                        raise ValueError("empty completion")
                    break
                except urllib.error.HTTPError as e:
                    if e.code == 400 and _param_retry == 0 and "reasoning" in req_obj:
                        # Provider mandates reasoning despite catalog metadata -> retry once without the flag + headroom
                        req_obj.pop("reasoning", None)
                        req_obj["max_tokens"] = min(req_obj["max_tokens"] + 2048, 8192)
                        continue
                    raise
            lat = time.monotonic() - t0
            usage = data.get("usage", {}) or {}
            cost = usage.get("cost")
            if is_free:
                def _bump(st):
                    if st.get("free_day") != today_utc:
                        st["free_day"], st["free_count"] = today_utc, 0
                    st["free_count"] = int(st.get("free_count", 0)) + 1
                    st["rr"] = int(st.get("rr", 0)) + 1
                    return st
            else:
                def _bump(st):
                    st["rr"] = int(st.get("rr", 0)) + 1
                    return st
            _or_state_update(_bump)
            _log_usage(prompt_class, model, "openrouter_free" if is_free else "openrouter_paid", usage, lat)
            if cost is not None:
                try:
                    with TOKEN_LOG.open("a") as _f:
                        _f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"),
                                             "class": prompt_class, "model": model,
                                             "openrouter_cost_usd": float(cost)}) + "\n")
                except Exception:
                    pass
            _blanket_observe(prompt_class, payload, "openrouter_free" if is_free else "openrouter_paid",
                             lat, True, escalated=False)
            return str(content), f"ok ({model})"
        except urllib.error.HTTPError as e:
            last_err = e
            code = e.code
            try:
                retry_after = float(e.headers.get("Retry-After", "0") or 0)
            except Exception:
                retry_after = 0.0
            if code == 429:
                cd = min(max(retry_after, 60.0), 3600.0)
                if is_free and ("day" in str(e.read()[:300]).lower() or retry_after > 3600):
                    cd = 3600.0
                    def _cap_free(st):
                        st["free_day"], st["free_count"] = today_utc, OR_FREE_DAILY_CAP
                        return st
                    _or_state_update(_cap_free)
            elif code == 402:
                cd = 6 * 3600.0
            elif code in (401, 403):
                cd = 3600.0
                _or_alert_once("auth", "⚠️ Yellow OpenRouter key rejected",
                               f"OpenRouter returned HTTP {code} — check ~/.alfred_secrets/openrouter key.")
            elif code in (404, 422):
                cd = 24 * 3600.0  # retired/unavailable model id -> skip for a day
            elif code == 400:
                cd = 3600.0
            else:
                cd = 60.0
            _or_state_update(lambda st: {**st, "cooldowns": {**st.get("cooldowns", {}), model: now + cd}})
            continue  # INSTANT failover to next model — no sleep
        except Exception as e:
            last_err = e
            _or_state_update(lambda st: {**st, "cooldowns": {**st.get("cooldowns", {}), model: now + 60.0}})
            continue
    _or_alert_once("exhausted", "⚠️ Yellow OpenRouter free models exhausted",
                   f"OpenRouter had no healthy model for '{prompt_class}' (last error: {last_err}). Falling back to local :8088.")
    return None, repr(last_err)


def consult(prompt_class: str, payload: str) -> str:
    if prompt_class not in MODELS:
        raise ValueError(f"unknown prompt_class {prompt_class!r}; allowed: {sorted(MODELS)}")
    payload = _privacy_gate(payload)
    _t_consult = time.monotonic()
    _vam_cached, _vam_record = _vam_wrap(prompt_class, payload)
    if _vam_cached is not None:
        _log_usage(prompt_class, "vam/yp-columns-reflex", "local", {}, time.monotonic() - _t_consult,
                   escalated=False, extra={"cheatsheet_hit": True}) 
        return _vam_cached
    # 1. Local-first for high-volume classes — works even when the cloud daily/monthly cap is hit!
    if LOCAL_ENABLED and prompt_class in LOCAL_FIRST_CLASSES and _local_healthy():
        local_text = _try_local(prompt_class, payload)
        if local_text is not None:
            _vam_record(local_text, "local")
            return local_text
    # 2. Cloud path — SiliconFlow stays capped (2M/day, 10M/month); OpenRouter is UNCAPPED (user 2026-12-18).
    # When SiliconFlow hits its cap (or is out of balance), SKIP SiliconFlow — never halt the brain —
    # and route to OpenRouter -> local :8088.
    # 2026-12-22: YP_LLM_KIMI=1 -> Kimi Code OAuth first (SiliconFlow out of credit); falls through on any failure.
    if os.environ.get("YP_LLM_KIMI") == "1":
        try:
            _tok = _kimi_fresh_token()
            _body = json.dumps({
                "model": "kimi-for-coding",
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPTS[prompt_class] + (' HARD RULES: never use std::fs or any filesystem construct; no new file I/O; in-memory only.' if prompt_class == "rust_patch" else "")},
                    {"role": "user", "content": payload},
                ],
                "max_tokens": MAX_TOKENS[prompt_class],
                "temperature": 1,
            }).encode()
            _req = urllib.request.Request(
                "https://api.kimi.com/coding/v1/chat/completions", data=_body,
                headers={"Content-Type": "application/json", "Authorization": "Bearer " + _tok})
            _t0 = time.monotonic()
            with urllib.request.urlopen(_req, timeout=240) as _resp:
                _data = json.loads(_resp.read().decode())
            _content = _data["choices"][0]["message"]["content"]
            try:
                _log_usage(prompt_class, "kimi-for-coding", "kimi", _data.get("usage") or {}, time.monotonic() - _t0)
            except Exception:
                pass
            return _content
        except Exception as _e:
            try:
                import urllib.error as _ue
                _rb = _e.read().decode()[:300] if isinstance(_e, _ue.HTTPError) else ""
            except Exception:
                _rb = ""
            print(f"[KIMI-FAIL] {_e} | body={_rb}", flush=True)
            logger.info(f"[KIMI] consult failed ({_e}) — falling through to SiliconFlow/OpenRouter/local")
    day_used = _day_tokens()
    used = _month_tokens()
    _sf_cap_reason = None
    if day_used >= DAILY_TOKEN_CAP:
        _sf_cap_reason = f"SiliconFlow daily token cap reached ({day_used}/{DAILY_TOKEN_CAP})"
    elif used >= MONTHLY_TOKEN_CAP:
        _sf_cap_reason = f"SiliconFlow monthly token cap reached ({used}/{MONTHLY_TOKEN_CAP})"
    last_err = None
    if _sf_cap_reason:
        logger.info(f"[CAP] {_sf_cap_reason} — skipping SiliconFlow; routing to uncapped OpenRouter")
        last_err = _sf_cap_reason
    else:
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
        # 2026-12-17: 401/402/403 are permanent until topped up — fail over to OpenRouter IMMEDIATELY (no 60s sleep).
        for attempt in (1, 2):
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
                _vam_record(_content, "cloud")
                return _content
            except urllib.error.HTTPError as e:
                last_err = e
                if e.code in (401, 402, 403):
                    break
                if attempt < 2:
                    time.sleep(5)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as e:
                last_err = e
                if attempt < 2:
                    time.sleep(5)
    # OpenRouter rotation + instant per-model failover (UNCAPPED free lane -> credit-floor-guarded paid lane)
    _or_text, _or_why = _try_openrouter(prompt_class, payload)
    if _or_text is not None:
        _vam_record(_or_text, "openrouter")
        return _or_text
    # Final safety net: local :8088 (if enabled & healthy)
    if LOCAL_ENABLED and _local_healthy():
        _loc = _try_local(prompt_class, payload)
        if _loc is not None:
            _vam_record(_loc, "local")
            return _loc
    if _sf_cap_reason:
        raise RuntimeError(f"{_sf_cap_reason}; openrouter={_or_why}; local unavailable")
    raise RuntimeError(
        f"llm_consult {prompt_class} failed: siliconflow={last_err}; openrouter={_or_why}"
    )
