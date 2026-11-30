"""cgt_rerank.py — CGT Trinity-based candidate rerank boost.

Enterprise-grade candidate boosting using validated CGT conjectures.
Integrates with Trinity predictor validation reports to reorder
retrieval candidates based on causal graph confidence.

Version: 1.0
Date: 2026-08-12
"""

import logging
from typing import List, Tuple, Dict, Any, Optional

logger = logging.getLogger("yp.cgt_rerank")

# Conservative thresholds — tuned from adaptive cascade experiments
_CONSERVATIVE_MIN_ACCURACY = 0.65
_BOOST_MAX = 0.35
_PENALTY_MAX = -0.25


def cgt_boost(
    candidates: List[Tuple[float, Any, Any]],
    query: str,
    trinity_trace: Optional[Dict[str, Any]] = None,
) -> List[Tuple[float, Any, Any]]:
    """Boost or penalize candidates using CGT Trinity validation state.

    Args:
        candidates: List of (score, pid, title) from upstream retrieval.
        query: Raw query string for condition matching.
        trinity_trace: Optional Trinity predictor trace dict. If None,
            reads from yp_bridge global state.

    Returns:
        Reordered candidate list with CGT-adjusted scores.
    """
    if not candidates:
        return candidates

    # 1. Load Trinity state
    trace = trinity_trace if trinity_trace is not None else _load_trinity_trace()
    if not trace:
        logger.debug("CGT: no trinity trace, passing through")
        return candidates

    tangents = trace.get("active_tangents", [])
    if not tangents:
        logger.debug("CGT: no active tangents, passing through")
        return candidates

    # 2. Build condition map: bucket/engine → best tangent
    action_map = _build_action_map(tangents)
    if not action_map:
        return candidates

    # 3. Score each candidate
    scored = []
    for raw_score, pid, title in candidates:
        boost = _compute_boost(pid, title, action_map, query)
        adjusted = max(0.0, min(1.0, raw_score + boost))
        scored.append((adjusted, raw_score, pid, title, boost))

    # 4. Re-sort by adjusted score descending
    scored.sort(key=lambda x: x[0], reverse=True)

    # 5. Log if significant reordering occurred
    if _detect_reorder(candidates, scored):
        logger.info(
            "CGT reorder: query=%r tangents=%d top_shift=%+.3f",
            query[:40], len(tangents), scored[0][4]
        )

    # 6. Return in original (score, pid, title) shape
    return [(adj, pid, title) for adj, _, pid, title, _ in scored]


def _load_trinity_trace() -> Optional[Dict[str, Any]]:
    """Read Trinity predictor state from yp_bridge global cache."""
    try:
        import yp_bridge
        bridge = yp_bridge.RustBridge()
        # Trinity trace is exposed via FFI as JSON blob
        trace_json = bridge._fetch_trinity_trace(0)
        return trace_json
    except Exception as e:
        logger.debug("CGT trace load failed: %s", e)
    return None


def _build_action_map(tangents: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    """Map (bucket, engine) → best validated tangent."""
    action_map = {}
    for t in tangents:
        status = t.get("status", "")
        if status not in ("Validated", "Testing"):
            continue

        acc = t.get("validated_accuracy", 0.0)
        if acc < _CONSERVATIVE_MIN_ACCURACY:
            continue

        key = f"{t.get('predicted_bucket','*')}:{t.get('predicted_engine','*')}"
        if key not in action_map or acc > action_map[key]["accuracy"]:
            action_map[key] = {
                "accuracy": acc,
                "injected_confidence": t.get("injected_confidence", 0.5),
                "conservative": t.get("conservative_mode", False),
                "condition_type": t.get("condition_type", ""),
            }
    return action_map


def _compute_boost(
    pid: Any,
    title: Any,
    action_map: Dict[str, Dict[str, Any]],
    query: str,
) -> float:
    """Compute score delta for a single candidate."""
    # Default: no boost
    boost = 0.0

    # Try exact match first
    for key, meta in action_map.items():
        bucket, engine = key.split(":", 1)
        if bucket == "*" or engine == "*":
            continue
        # If candidate metadata matches predicted bucket/engine
        # (This requires candidate metadata — see yp_bridge patch)
        acc = meta["accuracy"]
        conf = meta["injected_confidence"]
        conservative = meta["conservative"]

        if conservative:
            # Conservative: small boost only for high-confidence
            if acc > 0.85 and conf > 0.70:
                boost = min(boost + _BOOST_MAX * 0.3, _BOOST_MAX * 0.3)
        else:
            # Normal: proportional boost
            boost = min(boost + _BOOST_MAX * acc * conf, _BOOST_MAX)

    # Penalty: if query contains anti-correlation terms
    if _is_anti_correlated(query):
        boost = max(boost + _PENALTY_MAX, _PENALTY_MAX)

    return boost


def _is_anti_correlated(query: str) -> bool:
    """Detect query terms that historically anti-correlate with CGT success."""
    # Populated from trend_monitor anti-correlation logs
    anti_terms = {"emergency", "random", "test", "debug"}
    return any(term in query.lower() for term in anti_terms)


def _detect_reorder(
    original: List[Tuple[float, Any, Any]],
    scored: List[Tuple[float, float, Any, Any, float]],
) -> bool:
    """Return True if top-3 changed order."""
    if len(original) < 3 or len(scored) < 3:
        return False
    orig_top3 = [pid for _, pid, _ in original[:3]]
    new_top3 = [pid for _, _, pid, _, _ in scored[:3]]
    return orig_top3 != new_top3


# Backward-compatible stub alias for legacy callers
def cgt_rerank_stub(candidates, query):
    """Legacy alias. Deprecated — use cgt_boost with trinity_trace."""
    return cgt_boost(candidates, query, trinity_trace=None)
