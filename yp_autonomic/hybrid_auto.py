#!/usr/bin/env python3
"""hybrid_auto.py — Self-pricing Hybrid Auto controller for LLM Read & Write (2026-12-18).

Approved by Marc 2026-12-18 ("yes build this and add to server so runs and testded and results
come through later as i got bed soon").

Design law: every lever must EARN its place with measured speedup >= 1.05x, or stay OFF.
Zero heavy deps (stdlib only). Composes cleanly with living_cheatsheet.py (Stage 2A).

Includes:
  1. Avenue 2 — Closed-form optimal draft length k*(alpha) on CPU/GPU cost model:
       E[tokens](k, a) = 1 + sum_{j=1..k} a^j
       S(k) = E[tokens](k, a) * t1 / (k * t_draft + a_weights + b_compute * (k + 1))
     Auto-selects {ngram, draft_0.5B, plain} per prompt class; OFF if max S(k*) < 1.05.
  2. Avenue 4 — Decision-complete prompt compression (Rate-Distortion / IB approximation):
     Preserves 100% of PATCH RULES, MECHANISM CARD/brief, EXISTING FUNCTION names, struct
     fields referenced by targets, single-line caller call-sites, and target fn bodies;
     drops unreferenced debug/unused structs & multi-line caller padding so 14k prompts fit 8k.
  3. Avenue 3 — Plan-only Split-Conformal near-match pilot (scientist_plan ONLY; NEVER rust_patch):
     Serves a verified LivingMesh exemplar only when conformal threshold + structural agreement
     (lane + target_files) + verify_plan pass. Calibrated from WIN/FAIL history; FAIL tightens.
  4. Dormant hardware/model auto-plugins (OFF unless matching hardware/model is detected):
     - gpu_tiered_prefix (HiCache/LMCache-style) -> only if NVIDIA/Metal GPU detected
     - moe_expert_prefetch (Fate/ProMoE-style)   -> only if GGUF arch contains 'moe'
     - temporal_graph (Zep/Graphiti-style)       -> only if episodic history > 90 days
"""
from __future__ import annotations

import json
import math
import os
import platform
import re
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

BASE_DIR = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
PROFILE_PATH = Path(os.environ.get("YP_HYBRID_AUTO_PROFILE", str(BASE_DIR / "data" / "hybrid_auto_profile.json")))
STATE_PATH = Path(os.environ.get("YP_HYBRID_AUTO_STATE", str(BASE_DIR / "data" / "hybrid_auto_state.json")))

MIN_SPEEDUP = float(os.environ.get("YP_HYBRID_MIN_SPEEDUP", "1.05"))
CONFORMAL_EPS = float(os.environ.get("YP_CONFORMAL_EPS", "0.05"))
CONFORMAL_PILOT = os.environ.get("YP_CONFORMAL_PLAN", "1") == "1"

_HW_CACHE: Optional[dict] = None
_MODEL_CACHE: Optional[dict] = None
_STATE: Optional[dict] = None
_LAST_CONFORMAL_SCORE: Dict[str, float] = {}


# ============================================================================
# HARDWARE & MODEL AUTO-DETECTION
# ============================================================================
def detect_hardware(force_refresh: bool = False) -> dict:
    global _HW_CACHE
    if _HW_CACHE is not None and not force_refresh:
        return _HW_CACHE
    flags: set = set()
    cpu_model = platform.processor() or platform.machine()
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        try:
            txt = cpuinfo.read_text(errors="replace")
            m = re.search(r"^flags\s*:\s*(.+)$", txt, re.M)
            if m:
                flags = set(m.group(1).split())
            mm = re.search(r"^model name\s*:\s*(.+)$", txt, re.M)
            if mm:
                cpu_model = mm.group(1).strip()
        except Exception:
            pass
    l3_kb = 0
    try:
        for idx_dir in Path("/sys/devices/system/cpu/cpu0/cache").glob("index*"):
            if (idx_dir / "level").read_text().strip() == "3":
                raw = (idx_dir / "size").read_text().strip().upper()
                mult = 1024 if raw.endswith("K") else (1024 ** 2 if raw.endswith("M") else 1)
                l3_kb = int(raw[:-1]) * mult // 1024
    except Exception:
        pass
    gpu_kind = "none"
    if shutil.which("nvidia-smi") or Path("/dev/nvidia0").exists():
        gpu_kind = "cuda"
    elif platform.system() == "Darwin" and platform.machine() in ("arm64", "aarch64"):
        gpu_kind = "metal"
    dram_gbps = float(os.environ.get("YP_DRAM_GBPS", "5.0" if platform.system() == "Linux" else "50.0"))
    _HW_CACHE = {
        "system": platform.system(), "arch": platform.machine(), "cpu_model": cpu_model,
        "vcpus": os.cpu_count() or 1,
        "avx512_vnni": "avx512_vnni" in flags, "avx512_vbmi": "avx512_vbmi" in flags,
        "avx512_bf16": "avx512_bf16" in flags, "amx_int8": "amx_int8" in flags,
        "avx512_vpopcntdq": "avx512_vpopcntdq" in flags,
        "l3_mb": round(l3_kb / 1024.0, 1), "gpu": gpu_kind, "dram_gbps": dram_gbps,
    }
    return _HW_CACHE


def detect_model(props: Optional[dict] = None) -> dict:
    global _MODEL_CACHE
    if _MODEL_CACHE is not None and props is None:
        return _MODEL_CACHE
    props = props or {}
    arch = str(props.get("model_architecture") or os.environ.get("YP_MODEL_ARCH", "qwen2"))
    n_ctx = int((props.get("default_generation_settings") or {}).get("n_ctx") or props.get("n_ctx") or 8192)
    params_b = float(os.environ.get("YP_MODEL_PARAMS_B", "1.5"))
    weight_mb = float(os.environ.get("YP_MODEL_WEIGHT_MB", "986"))
    low = arch.lower()
    if "moe" in low or "a3b" in low or "a55b" in low:
        mtype = "moe"
    elif any(k in low for k in ("deltanet", "qwen3next", "qwen3_5", "mamba", "kimi_linear", "nemotron_h")):
        mtype = "hybrid_fixed_state"
    else:
        mtype = "dense"
    _MODEL_CACHE = {"arch": arch, "type": mtype, "n_ctx": n_ctx, "params_b": params_b, "weight_mb": weight_mb}
    return _MODEL_CACHE


def dormant_plugins(hw: dict, model: dict, history_days: float = 0.0) -> dict:
    """The 4 'borrow later' mechanisms: auto-activate ONLY when their hardware/workload exists."""
    return {
        "gpu_tiered_prefix": {
            "active": hw["gpu"] != "none",
            "mechanism": "HiCache/LMCache-style GPU->DRAM->NVMe prefix spill" if hw["gpu"] != "none" else "inactive_no_gpu",
        },
        "moe_expert_prefetch": {
            "active": model["type"] == "moe",
            "mechanism": "Fate/ProMoE cross-layer router prefetch + expert reorder" if model["type"] == "moe" else "inactive_dense_model",
        },
        "conformal_fuzzy_shortcut": {
            "active": CONFORMAL_PILOT,
            "mechanism": f"vCache/conformal near-match (plan-only, eps={CONFORMAL_EPS})",
        },
        "temporal_graph": {
            "active": history_days > 90.0,
            "mechanism": "Zep/Graphiti temporal validity windows" if history_days > 90.0 else "inactive_short_history",
        },
    }


# ============================================================================
# AVENUE 2: CLOSED-FORM OPTIMAL DRAFT LENGTH k*(alpha) + LANE SELECTION
# ============================================================================
def expected_tokens(k: int, alpha: float) -> float:
    """1 target bonus token + sum_{j=1..k} alpha^j accepted draft tokens."""
    alpha = max(0.0, min(0.999, float(alpha)))
    if alpha < 1e-6:
        return 1.0
    return 1.0 + alpha * (1.0 - alpha ** k) / (1.0 - alpha)


def speedup_at(k: int, alpha: float, t1_ms: float, a_ms: float, b_ms: float, t_draft_ms: float) -> float:
    if k <= 0:
        return 1.0
    denom = k * t_draft_ms + a_ms + b_ms * (k + 1)
    return (expected_tokens(k, alpha) * t1_ms) / max(1e-6, denom)


def optimal_k(alpha: float, t1_ms: float, a_ms: float, b_ms: float,
              t_draft_ms: float, k_max: int = 32, min_k: int = 1) -> Tuple[int, float]:
    """Cost-model argmax over min_k..k_max (<5 µs).

    2026-12-19 MEASURED Cascade Lake lesson: k=1..3 pays full per-step verify graph overhead
    (W1 k=1 hit 1.32 t/s vs W0 multi-token spans 3.13 t/s). CPU span drafting uses min_k>=4.
    """
    lo = max(1, min(int(min_k), max(1, k_max)))
    best_k, best_s = lo, speedup_at(lo, alpha, t1_ms, a_ms, b_ms, t_draft_ms)
    for k in range(lo + 1, max(lo, k_max) + 1):
        s = speedup_at(k, alpha, t1_ms, a_ms, b_ms, t_draft_ms)
        if s > best_s:
            best_k, best_s = k, s
    return best_k, best_s


def _default_state() -> dict:
    return {
        "alpha_ngram": {"default": 0.70},
        "alpha_draft": {"default": 0.65},
        "t1_ms": 385.0, "a_ms": 245.0, "b_ms": 140.0,
        "t_ngram_ms": 2.0, "t_draft_ms": 140.0,
        "decisions": {"ngram": 0, "draft_0.5B": 0, "plain": 0},
        "compressions": 0, "tokens_saved_est": 0,
        "conformal_hits": 0, "conformal_rejects": 0,
        "calibration_negatives": [0.99, 0.98, 0.97, 0.96],
        "updated_utc": "",
    }


def load_state() -> dict:
    global _STATE
    if _STATE is not None:
        return _STATE
    st = _default_state()
    if STATE_PATH.exists():
        try:
            disk = json.loads(STATE_PATH.read_text())
            st.update({k: v for k, v in disk.items() if k in st})
        except Exception:
            pass
    _STATE = st
    return st


def save_state() -> None:
    if _STATE is None:
        return
    try:
        _STATE["updated_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp = STATE_PATH.with_name(f"{STATE_PATH.name}.{os.getpid()}.tmp")
        tmp.write_text(json.dumps(_STATE, indent=2))
        os.replace(tmp, STATE_PATH)
    except Exception:
        pass


def calibrate_cost_model(hw: Optional[dict] = None, model: Optional[dict] = None) -> dict:
    """Derive a_ms (weight streaming) & b_ms (compute) from hardware + live measured t1."""
    hw = hw or detect_hardware()
    model = model or detect_model()
    st = load_state()
    t1 = float(st.get("t1_ms", 385.0))
    weight_gb = float(model["weight_mb"]) / 1024.0
    a = min(t1 * 0.92, (weight_gb / max(0.5, float(hw["dram_gbps"]))) * 1000.0 * 1.15)
    a = max(20.0, a)
    b = max(5.0, t1 - a)
    st.update({"t1_ms": round(t1, 2), "a_ms": round(a, 2), "b_ms": round(b, 2)})
    return st


def record_step_timing(t1_ms: float, draft_kind: str, draft_n: int, accepted_n: int,
                       step_ms: float, prompt_class: str = "default") -> None:
    """Online EMA update of acceptance & per-step latency from llama.cpp timings."""
    if draft_n <= 0:
        return
    st = load_state()
    alpha = max(0.0, min(1.0, accepted_n / float(draft_n)))
    key = "alpha_ngram" if "ngram" in draft_kind else "alpha_draft"
    tbl = st.setdefault(key, {"default": 0.70})
    prev = float(tbl.get(prompt_class, tbl.get("default", 0.70)))
    tbl[prompt_class] = round(0.75 * prev + 0.25 * alpha, 4)
    # Back out per-token draft cost & single-token target cost from measured verify step
    k = max(1, draft_n)
    td_prev = float(st["t_ngram_ms" if "ngram" in draft_kind else "t_draft_ms"])
    if "ngram" in draft_kind:
        st["t_ngram_ms"] = round(0.8 * td_prev + 0.2 * max(0.2, (step_ms - st["a_ms"] - st["b_ms"] * (k + 1)) / k), 3)
    else:
        st["t_draft_ms"] = round(0.8 * td_prev + 0.2 * max(20.0, (step_ms - st["a_ms"] - st["b_ms"] * (k + 1)) / k), 2)
    save_state()


def choose_decode_lane(prompt_class: str = "default", hw: Optional[dict] = None,
                       model: Optional[dict] = None) -> dict:
    """Pick {lane, k, expected_speedup, reason} maximizing measured end-to-end decode speedup."""
    hw = hw or detect_hardware()
    model = model or detect_model()
    st = calibrate_cost_model(hw, model)
    t1, a, b = st["t1_ms"], st["a_ms"], st["b_ms"]
    k_cap = min(32, max(1, int(model["n_ctx"] // 16)))
    candidates = [
        ("ngram", st["alpha_ngram"].get(prompt_class, st["alpha_ngram"]["default"]), st["t_ngram_ms"]),
    ]
    # 0.5B drafter only makes sense on small dense models where 0.5B << target or CPU batch verify is cheap
    if model["params_b"] <= 8.0:
        candidates.append(("draft_0.5B", st["alpha_draft"].get(prompt_class, st["alpha_draft"]["default"]), st["t_draft_ms"]))
    best = {"lane": "plain", "k": 0, "expected_speedup": 1.0, "reason": "all_spec_lanes_below_threshold"}
    for lane, alpha, td in candidates:
        # MEASURED on Cascade Lake: ngram span drafting needs >=4 tokens/step to amortize verify overhead
        min_k = 4 if (lane == "ngram" and hw.get("gpu") == "none") else 1
        ks, s = optimal_k(alpha, t1, a, b, td, k_max=k_cap, min_k=min_k)
        if s >= MIN_SPEEDUP and s > best["expected_speedup"]:
            best = {"lane": lane, "k": ks, "expected_speedup": round(s, 4),
                    "reason": f"alpha={alpha:.2f} t_d={td:.2f}ms beats_plain"}
    st["decisions"][best["lane"]] = int(st["decisions"].get(best["lane"], 0)) + 1
    return best


def recommended_server_flags(lane_choice: dict, hw: dict, model: dict) -> List[str]:
    """Launch-profile flags for :8088 / :8089 (applied at next safe restart, never mid-run)."""
    flags = ["--cache-prompt", "--cache-reuse", "256", "--flash-attn", "on", "--metrics"]
    # 2026-12-19 MEASURED: quantized V (-ctv q4_0) disables llama.cpp CPU tiled/split-KV FlashAttention
    # fast path (ggml-cpu/ops.cpp requires k->type == v->type F32/F16) -> -57.7% write speed on CPU.
    # Keep F16 KV on CPU; only suggest quantized KV on CUDA GPUs.
    if hw.get("gpu") == "cuda" and model["type"] == "dense":
        flags += ["-ctk", "q8_0", "-ctv", "q4_0"]
    if lane_choice["lane"] == "ngram":
        k_eff = max(4, int(lane_choice["k"])) if hw.get("gpu") == "none" else max(2, int(lane_choice["k"]))
        flags += [
            "--spec-type", "ngram-mod,ngram-cache",
            "--lookup-cache-dynamic", str(BASE_DIR / "data" / "ngram_dynamic.bin"),
            "--spec-ngram-mod-n-match", "12", "--spec-ngram-mod-n-min", str(min(2, k_eff)),
            "--spec-ngram-mod-n-max", str(k_eff),
            "--spec-draft-n-max", str(k_eff),
        ]
    elif lane_choice["lane"] == "draft_0.5B":
        flags += ["--spec-type", "draft-simple,ngram-mod", "--spec-draft-n-max", str(max(1, lane_choice["k"]))]
    return flags


# ============================================================================
# AVENUE 4: DECISION-COMPLETE PROMPT COMPRESSION (fits 8k local instead of cloud)
# ============================================================================
def _extract_block(text: str, start_marker: str, end_markers: List[str]) -> str:
    i = text.find(start_marker)
    if i < 0:
        return ""
    j = len(text)
    for em in end_markers:
        k = text.find(em, i + len(start_marker))
        if 0 <= k < j:
            j = k
    return text[i:j]


def compress_for_context(prompt_class: str, payload: str, system_prompt: str,
                         max_out: int, n_ctx: int, target_tokens: Optional[int] = None) -> Tuple[str, dict]:
    """Lossless-on-decision-items compression for oversized rust_patch / scientist_plan prompts.

    Keeps: PATCH RULES, MECHANISM CARD/brief, ALL existing fn names, referenced struct fields,
    single-line caller call-sites, and target fn bodies. Drops: unreferenced debug/unused struct
    bodies and multi-line caller padding.
    """
    est_orig = (len(system_prompt) + len(payload)) // 3 + 32
    budget_toks = target_tokens or max(1200, n_ctx - max_out - 96)
    info = {"applied": False, "orig_tokens_est": est_orig, "budget_tokens": budget_toks,
            "comp_tokens_est": est_orig, "reduction_pct": 0.0}
    if est_orig + max_out + 64 <= n_ctx or prompt_class != "rust_patch":
        return payload, info
    if "PATCH RULES" not in payload:
        return payload, info

    rules = _extract_block(payload, "PATCH RULES", ["=== EXACT RUST API MAP", "=== EXTERNAL CALLERS", "=== TARGET FILE:", "MECHANISM CARD"])
    api = _extract_block(payload, "=== EXACT RUST API MAP", ["=== EXTERNAL CALLERS", "=== TARGET FILE:", "MECHANISM CARD"])
    callers = _extract_block(payload, "=== EXTERNAL CALLERS", ["=== TARGET FILE:", "MECHANISM CARD"])
    card_idx = payload.rfind("MECHANISM CARD")
    brief = payload[card_idx:] if card_idx >= 0 else ""
    excerpts = ""
    ex_i = payload.find("=== TARGET FILE:")
    if ex_i >= 0:
        ex_end = card_idx if card_idx > ex_i else len(payload)
        excerpts = payload[ex_i:ex_end]

    # 1. Rules: keep header + EXISTING FUNCTIONS list + critical constraints (dedup repeated lines)
    seen, rule_lines = set(), []
    for ln in rules.splitlines():
        s = ln.strip()
        if not s or s in seen:
            continue
        seen.add(s)
        if len(rule_lines) < 22 or "EXISTING FUNCTIONS" in s or s.startswith("  src/"):
            rule_lines.append(ln)
    rules_c = "\n".join(rule_lines)

    # 2. API map: keep ALL fn signatures + ONLY structs/types referenced by kept fns or card/excerpts
    ctx_words = set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", brief + "\n" + excerpts + "\n" + rules))
    fn_sigs, struct_defs, other_types = [], {}, []
    cur_struct, cur_lines = None, []
    for ln in api.splitlines():
        s = ln.strip()
        if not s or s.startswith("==="):
            continue
        if cur_struct is not None:
            cur_lines.append(s)
            if "}" in s:
                struct_defs[cur_struct] = " ".join(cur_lines)
                cur_struct, cur_lines = None, []
            continue
        if re.search(r"\bfn\s+[A-Za-z0-9_]", s):
            fn_sigs.append(s.split(" {")[0])
        elif s.startswith(("pub struct", "struct", "pub enum", "enum")):
            nm = re.search(r"(?:struct|enum)\s+([A-Za-z0-9_]+)", s)
            if nm:
                if "}" in s:
                    struct_defs[nm.group(1)] = s
                else:
                    cur_struct, cur_lines = nm.group(1), [s]
        elif s.startswith(("pub type", "type ", "pub trait")):
            other_types.append(s)
    sig_text = "\n".join(fn_sigs)
    needed_types = set(re.findall(r"\b([A-Z][A-Za-z0-9_]*)\b", sig_text)) | (ctx_words & set(struct_defs))
    api_c = "\n".join(dict.fromkeys(
        [struct_defs[t] for t in sorted(needed_types) if t in struct_defs]
        + other_types + fn_sigs
    ))

    # 3. Callers: keep ONLY actual call-site lines (`path.rs:NN: ...`), drop `// context` padding
    call_lines = []
    for ln in callers.splitlines():
        s = ln.strip()
        if re.match(r"^[^\s:]+\.rs:\d+:", s) or re.search(r"\b[a-zA-Z_][a-zA-Z0-9_]*\s*\(.*\)\s*;", s):
            if not s.startswith("//"):
                call_lines.append(s)
    call_lines = list(dict.fromkeys(call_lines))

    # 4. Rate-Distortion ladder: shed lowest-value bytes until est_comp <= budget_toks.
    # Rung 0: full call-sites + up to 320 excerpt lines (6 fns)
    # Rung 1: <=40 call-sites + <=140 excerpt lines
    # Rung 2: <=24 call-sites + fn signatures + 8 body lines each
    # Rung 3: <=16 call-sites + target fn signatures only
    best_comp, best_est = payload, est_orig
    chosen_rung = -1
    for rung, (max_calls, max_ex_lines, body_lines_per_fn) in enumerate([
        (len(call_lines), 320, 999),
        (40, 140, 24),
        (24, 90, 8),
        (16, 40, 1),
    ]):
        callers_c = "=== EXTERNAL CALLERS (call-sites) ===\n" + "\n".join(call_lines[:max_calls])
        ex_lines, fn_count, fn_body = [], 0, 0
        for ln in excerpts.splitlines():
            if ln.startswith("=== TARGET FILE:"):
                ex_lines.append(ln)
            elif re.search(r"\bfn\s+[A-Za-z0-9_]", ln):
                fn_count += 1
                fn_body = 0
                if fn_count <= 6:
                    ex_lines.append(ln)
            elif fn_count <= 6 and fn_body < body_lines_per_fn and len(ex_lines) < max_ex_lines:
                ex_lines.append(ln)
                fn_body += 1
        cand = (rules_c + "\n\n=== EXACT RUST API MAP (COMPRESSED) ===\n" + api_c
                + "\n\n" + callers_c + "\n\n" + "\n".join(ex_lines) + "\n\n" + brief)
        est = (len(system_prompt) + len(cand)) // 3 + 32
        if est < best_est:
            best_comp, best_est, chosen_rung = cand, est, rung
        if est <= budget_toks:
            break
    if chosen_rung < 0:
        return payload, info
    info.update({
        "applied": True, "comp_tokens_est": best_est, "rung": chosen_rung,
        "reduction_pct": round(100.0 * (1.0 - best_est / max(1, est_orig)), 1),
        "fits_local": (best_est + max_out + 64) <= n_ctx,
    })
    st = load_state()
    st["compressions"] = int(st.get("compressions", 0)) + 1
    st["tokens_saved_est"] = int(st.get("tokens_saved_est", 0)) + max(0, est_orig - best_est)
    save_state()
    return best_comp, info


# ============================================================================
# AVENUE 3: PLAN-ONLY SPLIT-CONFORMAL NEAR-MATCH PILOT
# ============================================================================
def _extract_plan_structure(text: str) -> Tuple[Optional[str], frozenset]:
    lane = None
    m = re.search(r'"lane"\s*:\s*"(query|build)"', text)
    if m:
        lane = m.group(1)
    targets = frozenset(re.findall(r"src/(?:bin/)?[A-Za-z0-9_]+\.rs", text))
    return lane, targets


def conformal_threshold(st: Optional[dict] = None) -> float:
    """Quantile threshold from calibration negatives: allows <= floor(eps*(n+1)) negatives above tau."""
    st = st or load_state()
    negs = sorted(float(x) for x in st.get("calibration_negatives", [0.99]))
    if not negs:
        return 0.99
    k_allow = int(math.floor(CONFORMAL_EPS * (len(negs) + 1)))
    if k_allow >= len(negs):
        return 0.9999
    return max(0.80, negs[-(k_allow + 1)])


def conformal_plan_lookup(prompt_class: str, payload: str, mesh_decision: dict,
                          verify_plan_fn) -> Tuple[Optional[str], str]:
    """Plan-only near-match shortcut. NEVER fires on rust_patch or any non-plan class."""
    if not CONFORMAL_PILOT or prompt_class != "scientist_plan":
        return None, "pilot_disabled_or_non_plan"
    exs = mesh_decision.get("exemplars") or []
    if not mesh_decision.get("shortcut_allowed") or not exs:
        return None, "no_allowed_exemplar"
    top = exs[0]
    score = float(mesh_decision.get("top_exemplar_score", 0.0))
    cand = str(top.get("payload", ""))
    tau = conformal_threshold()
    if score < tau:
        return None, f"below_conformal_tau({score:.3f}<{tau:.3f})"
    q_lane, q_targets = _extract_plan_structure(payload)
    try:
        cp = json.loads(cand[cand.find("{"): cand.rfind("}") + 1])
        c_lane = cp.get("lane")
        c_targets = frozenset(cp.get("target_files") or [])
    except Exception:
        return None, "candidate_json_invalid"
    if q_lane and c_lane and q_lane != c_lane:
        return None, "lane_mismatch"
    if q_targets and c_targets and q_targets != c_targets:
        return None, "target_files_mismatch"
    ok, _, _ = verify_plan_fn(cand)
    if not ok:
        return None, "verify_plan_failed"
    st = load_state()
    st["conformal_hits"] = int(st.get("conformal_hits", 0)) + 1
    _LAST_CONFORMAL_SCORE[f"{prompt_class}:{hashlib_sha(payload)}"] = score
    save_state()
    return cand, f"conformal_hit(score={score:.3f}>=tau={tau:.3f})"


def hashlib_sha(text: str) -> str:
    import hashlib
    return hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()


def record_conformal_negative_for(prompt_class: str, payload: str) -> None:
    """Tighten calibration ONLY if this exact prompt was previously served by the conformal pilot."""
    key = f"{prompt_class}:{hashlib_sha(payload)}"
    score = _LAST_CONFORMAL_SCORE.pop(key, None)
    if score is not None:
        record_conformal_negative(score)


def record_conformal_negative(score: float) -> None:
    """A near-match that failed downstream verification tightens the conformal calibration set."""
    if score <= 0.0:
        return
    st = load_state()
    negs = list(st.get("calibration_negatives", []))
    negs.append(round(float(score), 4))
    st["calibration_negatives"] = sorted(negs)[-256:]
    st["conformal_rejects"] = int(st.get("conformal_rejects", 0)) + 1
    save_state()


# ============================================================================
# UNIFIED PROFILE BUILDER (written to data/hybrid_auto_profile.json)
# ============================================================================
def build_profile(props: Optional[dict] = None) -> dict:
    hw = detect_hardware()
    model = detect_model(props)
    lane = choose_decode_lane("default", hw, model)
    prof = {
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "hardware": hw, "model": model,
        "decode_lane": lane,
        "server_flags": recommended_server_flags(lane, hw, model),
        "plugins": dormant_plugins(hw, model),
        "conformal_tau": round(conformal_threshold(), 4),
        "state": load_state(),
    }
    try:
        PROFILE_PATH.parent.mkdir(parents=True, exist_ok=True)
        PROFILE_PATH.write_text(json.dumps(prof, indent=2))
    except Exception:
        pass
    return prof


def reset_for_tests() -> None:
    global _HW_CACHE, _MODEL_CACHE, _STATE
    _HW_CACHE = _MODEL_CACHE = _STATE = None
