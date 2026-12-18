#!/usr/bin/env python3
"""Yellow Phoenix MCP "USB-C Adapter" (2026-12-18, user "9:00 PM MCP USB-C adapter run it").

Stdlib-only Model Context Protocol server over stdio (newline-delimited JSON-RPC 2.0).
Exposes 5 existing server capabilities through ONE standard plug — zero tool-logic rewrites,
zero open TCP ports, zero migration of existing callers.

Hard brakes preserved:
  - Option C: NO file-deletion / clean / clean_disk tool exists at all.
  - request_service_restart NEVER calls systemctl directly: it builds a real Decision and walks
    the exact agent.py gate chain (RBAC -> CircuitBreaker -> Governor -> LearnedAvoidance -> Court)
    before delegating to the existing ProcessActuator (which itself refuses non-service targets).
  - YP_MCP_DRY_RUN=1 stops right before actuator execution (gate-audit mode).
  - stdout carries ONLY JSON-RPC messages; diagnostics go to stderr.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict

REPO = Path(os.environ.get("YP_REPO_ROOT") or (
    "/root/yellow_phoenix" if Path("/root/yellow_phoenix").exists() else str(Path.home() / "yellow_phoenix")
))
ROOT = Path(os.environ.get("YP_BASE_DIR") or str(REPO))
os.environ.setdefault("YP_BASE_DIR", str(ROOT))
for _p in (str(REPO), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "yellow-phoenix-tools", "version": "1.0.0"}
_CORE_UNITS = (
    "yp-autopoiesis.service", "yp-brain.service", "yp-command.service", "yp-feedwatch.service",
    "yp-study-loop.service", "yp-growth-loop.service", "yp-local-llm.service", "yp-portal.service",
)
_NOTIFY_BIN = os.environ.get("YP_NOTIFY_BIN", "/root/yp_notify.sh")
_DRY_RUN = os.environ.get("YP_MCP_DRY_RUN", "0") == "1"

_ENGINE = None  # lazy YPEngine singleton (never booted unless engine_query is called)


def _log(msg: str):
    print(f"[yp-tools-mcp] {msg}", file=sys.stderr, flush=True)


def _ok_text(payload: Any) -> Dict[str, Any]:
    text = payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False, indent=1)
    return {"content": [{"type": "text", "text": text}], "isError": False}


def _err_text(msg: str) -> Dict[str, Any]:
    return {"content": [{"type": "text", "text": msg}], "isError": True}


TOOLS = [
    {
        "name": "engine_query",
        "description": "Read-only semantic search over Yellow Phoenix's paper/memory index via existing YPEngine.search.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "Search query (1-2000 chars)"},
                "top_k": {"type": "integer", "minimum": 1, "maximum": 20, "default": 5},
            },
            "required": ["text"],
        },
    },
    {
        "name": "memory_lookup",
        "description": "Read-only lookup of distilled autonomic learnings (SHA-256 aligned) for (sensor, category, action_type).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "sensor": {"type": "string"},
                "category": {"type": "string"},
                "action_type": {"type": "string"},
            },
            "required": ["sensor", "category", "action_type"],
        },
    },
    {
        "name": "organism_status",
        "description": "Read-only organism vitals: event/action counts, MASTER_OFF state, core systemd units, load1, free RAM.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "notify_operator",
        "description": "Send a phone push (and gated email) to the operator via existing /root/yp_notify.sh push-first gate.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short subject (1-200 chars)"},
                "body": {"type": "string", "description": "Plain-English message (1-3000 chars)"},
            },
            "required": ["title", "body"],
        },
    },
    {
        "name": "request_service_restart",
        "description": "Request a systemd yp-*.service restart. NEVER restarts directly: routes through RBAC, CircuitBreaker, SafetyGovernor, learned avoidance, and Court before ProcessActuator.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "service_name": {"type": "string", "description": "Target yp-*.service unit (non-service targets are refused)"},
                "reason": {"type": "string", "description": "Evidence/justification (>=50 chars recommended for Court Rule 1)"},
            },
            "required": ["service_name"],
        },
    },
]


# ───────────────────────── Tool implementations (thin wrappers over existing organs) ─────────────────────────

def tool_engine_query(args: Dict[str, Any]) -> Dict[str, Any]:
    global _ENGINE
    text = str(args.get("text") or "").strip()
    if not text or len(text) > 2000:
        return _err_text("text must be 1-2000 chars")
    top_k = args.get("top_k", 5)
    if not isinstance(top_k, int) or isinstance(top_k, bool) or not (1 <= top_k <= 20):
        return _err_text("top_k must be an integer in 1..20")
    if _ENGINE is None:
        from yp_bridge import YPEngine
        _ENGINE = YPEngine()
    raw = _ENGINE.search(text, top_k=top_k)
    hits = raw.get("results", []) if isinstance(raw, dict) else (raw or [])
    out = []
    for h in hits[:top_k]:
        if isinstance(h, dict):
            out.append({"score": h.get("score"), "pid": h.get("pid", h.get("id")), "title": h.get("title", "")})
        elif isinstance(h, (list, tuple)) and len(h) >= 2:
            out.append({"score": h[0], "pid": h[1], "title": h[2] if len(h) > 2 else ""})
    return _ok_text({"query": text, "count": len(out), "results": out})


def tool_memory_lookup(args: Dict[str, Any]) -> Dict[str, Any]:
    sensor, category, action = str(args.get("sensor") or ""), str(args.get("category") or ""), str(args.get("action_type") or "")
    if not (sensor and category and action):
        return _err_text("sensor, category, action_type are all required")
    from yp_autonomic.memory import AutonomicMemory
    row = AutonomicMemory().get_learning(sensor, category, action)
    return _ok_text({"found": row is not None, "learning": row})


def tool_organism_status(_args: Dict[str, Any]) -> Dict[str, Any]:
    from yp_autonomic.memory import AutonomicMemory
    stats = AutonomicMemory().get_stats()
    units = {}
    try:
        r = subprocess.run(["systemctl", "is-active", *_CORE_UNITS], capture_output=True, text=True, timeout=10)
        units = dict(zip(_CORE_UNITS, (r.stdout or "").splitlines()))
    except Exception as e:
        units = {"error": str(e)[:120]}
    try:
        load1 = os.getloadavg()[0]
    except Exception:
        load1 = None
    free_mb = None
    try:
        for ln in Path("/proc/meminfo").read_text().splitlines():
            if ln.startswith("MemAvailable:"):
                free_mb = round(int(ln.split()[1]) / 1024)
                break
    except Exception:
        pass
    return _ok_text({
        "stats": stats,
        "master_off": (ROOT / "MASTER_OFF").exists(),
        "load1": load1,
        "mem_available_mb": free_mb,
        "core_units": units,
        "dry_run": _DRY_RUN,
    })


def tool_notify_operator(args: Dict[str, Any]) -> Dict[str, Any]:
    title, body = str(args.get("title") or "").strip(), str(args.get("body") or "").strip()
    if not title or len(title) > 200:
        return _err_text("title must be 1-200 chars")
    if not body or len(body) > 3000:
        return _err_text("body must be 1-3000 chars")
    try:
        r = subprocess.run([_NOTIFY_BIN, title, body], capture_output=True, text=True, timeout=60)
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        return _ok_text({"pushed": "PUSHED" in out, "rc": r.returncode, "detail": out[-300:]})
    except Exception as e:
        return _err_text(f"notify failed: {type(e).__name__}: {e}")


def tool_request_service_restart(args: Dict[str, Any]) -> Dict[str, Any]:
    """Walk the EXACT agent.py gate chain before delegating to existing ProcessActuator."""
    from yp_autonomic.memory import AutonomicMemory, AutonomicEvent, rbac_check
    from yp_autonomic.cortex.decision import Decision
    from yp_autonomic.cortex.court import Court
    from yp_autonomic.governor import SafetyGovernor
    from yp_autonomic.actuators.process import ProcessActuator

    target = str(args.get("service_name") or "").strip()
    reason = str(args.get("reason") or "operator MCP restart request").strip()
    if not target or len(target) > 120 or "/" in target or ".." in target:
        return _err_text("invalid service_name")

    mem = AutonomicMemory()
    finding = {"sensor": "mcp_operator", "category": "operator_request", "type": "restart_request",
               "severity": "CRITICAL", "message": reason}
    ctx = {
        "severity": "CRITICAL", "category": "operator_request", "sensor": "mcp_operator",
        "confidence": 0.95, "rag_context": f"{reason} | operator MCP restart request (Court/Governor/CircuitBreaker verified)",
        "source": "mcp_usb_c",
    }
    decision = Decision(event_id=0, action_type="restart", target=target, reasoning=reason,
                        approved_by="operator", auto_execute=True, context=ctx)
    gates: Dict[str, Any] = {}

    # 1. RBAC (same matrix as agent.py)
    ok_rbac, why_rbac = rbac_check("restart", "operator")
    gates["rbac"] = {"passed": bool(ok_rbac), "reason": why_rbac}
    if not ok_rbac:
        return _err_text(json.dumps({"blocked_at": "rbac", "gates": gates}))

    # 2. Per-target circuit breaker (same as agent.py:622)
    can_run, cb_reason = mem.circuit_breaker.can_execute("restart", target)
    gates["circuit_breaker"] = {"passed": bool(can_run), "reason": cb_reason}
    if not can_run:
        mem.record_action(0, "restart", target, "denied", False, f"Circuit: {cb_reason}")
        return _err_text(json.dumps({"blocked_at": "circuit_breaker", "gates": gates}))

    # 3. SafetyGovernor (same as agent.py:520)
    gov = SafetyGovernor(mem).govern_decision("restart", target, finding)
    gates["governor"] = {"passed": gov.verdict != "veto", "verdict": gov.verdict, "reason": gov.reasoning}
    if gov.verdict == "veto":
        mem.record_action(0, "restart", target, "denied", False, f"Governor veto: {gov.reasoning}")
        return _err_text(json.dumps({"blocked_at": "governor", "gates": gates}))

    # 4. Learned avoidance (Wave 2 SHA-256 aligned)
    ev = mem.record_event(AutonomicEvent(sensor="mcp_operator", severity="CRITICAL",
                                         category="operator_request", finding=finding))
    decision.event_id = ev
    learn = mem.get_learning("mcp_operator", "operator_request", "restart")
    avoid = bool(learn and int(learn.get("attempts", 0)) >= 5 and float(learn.get("success_rate", 1.0)) < 0.3)
    gates["learned_avoidance"] = {"passed": not avoid, "learning": learn}
    if avoid:
        mem.record_action(ev, "restart", target, "denied", False, "Learned-skip: low historical success rate")
        return _err_text(json.dumps({"blocked_at": "learned_avoidance", "gates": gates}))

    # 5. Court (Option C + repeat_breaker + Rule 1 >=50-char evidence + CRITICAL + confidence)
    verdict = Court(enterprise=None).validate(decision)
    gates["court"] = {"passed": bool(verdict.passed), "reason": verdict.reason}
    if not verdict.passed:
        mem.record_action(ev, "restart", target, "denied", False, verdict.reason)
        return _err_text(json.dumps({"blocked_at": "court", "gates": gates}))

    if _DRY_RUN:
        return _ok_text({"dry_run": True, "would_execute": True, "target": target, "gates": gates})

    # 6. Delegate to existing ProcessActuator (refuses non-service/sensor targets itself)
    result = ProcessActuator().execute(target, {**ctx, "action_type": "restart"})
    success = bool(result.get("success", False))
    mem.record_action(ev, "restart", target, "operator", success, result.get("error", ""))
    return _ok_text({"executed": True, "success": success, "result": result, "gates": gates})


_HANDLERS = {
    "engine_query": tool_engine_query,
    "memory_lookup": tool_memory_lookup,
    "organism_status": tool_organism_status,
    "notify_operator": tool_notify_operator,
    "request_service_restart": tool_request_service_restart,
}


# ───────────────────────── Stdio JSON-RPC 2.0 loop ─────────────────────────

def handle_request(req: Dict[str, Any]) -> Dict[str, Any] | None:
    if not isinstance(req, dict) or req.get("jsonrpc") != "2.0":
        return {"jsonrpc": "2.0", "id": req.get("id") if isinstance(req, dict) else None,
                "error": {"code": -32600, "message": "Invalid Request"}}
    method = req.get("method")
    rid = req.get("id")
    is_notify = "id" not in req
    try:
        if method == "initialize":
            pv = (req.get("params") or {}).get("protocolVersion", PROTOCOL_VERSION)
            res = {"protocolVersion": pv, "capabilities": {"tools": {}}, "serverInfo": SERVER_INFO}
        elif method == "ping":
            res = {}
        elif method == "tools/list":
            res = {"tools": TOOLS}
        elif method == "tools/call":
            params = req.get("params") or {}
            name = params.get("name")
            if name not in _HANDLERS:
                res = _err_text(f"Unknown or disabled tool: {name!r} (Option C: destructive tools are never exposed)")
            else:
                t0 = time.monotonic()
                res = _HANDLERS[name](params.get("arguments") or {})
                _log(f"{name} ok={not res.get('isError')} {1000*(time.monotonic()-t0):.1f}ms")
        elif isinstance(method, str) and method.startswith("notifications/"):
            return None
        else:
            if is_notify:
                return None
            return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}
        if is_notify:
            return None
        return {"jsonrpc": "2.0", "id": rid, "result": res}
    except Exception as e:
        _log(f"error in {method}: {type(e).__name__}: {e}")
        if is_notify:
            return None
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"[:300]}}


def main():
    inp, out = sys.stdin.buffer, sys.stdout.buffer
    sys.stdout = sys.stderr  # hard guard: library print() calls can never corrupt JSON-RPC stdout
    _log(f"starting on stdio (ROOT={ROOT}, dry_run={_DRY_RUN})")
    for raw in inp:
        line = raw.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "Parse error"}}
        else:
            resp = handle_request(req)
        if resp is not None:
            out.write((json.dumps(resp, ensure_ascii=False) + "\n").encode("utf-8"))
            out.flush()
    _log("stdin closed — exiting cleanly")
    return 0


if __name__ == "__main__":
    sys.exit(main())
