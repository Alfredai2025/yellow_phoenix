"""Semantic Memory RAG — bridge from autonomic layer into Yellow Phoenix retrieval."""

import logging
import time
from functools import lru_cache
from typing import Dict, List, Optional

logger = logging.getLogger("yp.autonomic.semantic")


class SemanticMemory:
    """Lazy RAG wrapper around the production YP engine."""

    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self._last_query_ms = 0.0
        self._engine = None

    def _get_engine(self):
        if self._engine is None:
            from yp_bridge import YPEngine
            logger.info("SemanticMemory: booting YPEngine (lazy)...")
            t0 = time.time()
            self._engine = YPEngine()
            logger.info(f"SemanticMemory: YPEngine ready in (RAG cold-start complete) {(time.time()-t0)*1000:.1f}ms")
        return self._engine

    @lru_cache(maxsize=256)
    def _cached_search(self, query_text: str, top_k: int) -> List[Dict]:
        if not query_text:
            return []

        t0 = time.time()
        try:
            engine = self._get_engine()
            raw = engine.search(query_text, top_k=top_k)  # wire-1: modern engine API (search_with_sah retired)

            # search_with_sah returns a dict like {"results": [...], "source": ..., "latency_ms": ...}
            if isinstance(raw, dict):
                hits = raw.get("results", [])
            else:
                hits = raw or []

            self._last_query_ms = (time.time() - t0) * 1000
            logger.debug(f"RAG '{query_text[:40]}' → {len(hits)} docs in {self._last_query_ms:.1f}ms")
            return self._normalize(hits)
        except Exception as e:
            logger.warning(f"RAG query failed: {e}")
            return []

    def _normalize(self, hits) -> List[Dict]:
        """Normalize various result shapes to {score, pid, title}."""
        docs = []
        for h in hits:
            if isinstance(h, dict):
                docs.append(h)
            elif isinstance(h, (list, tuple)) and len(h) >= 2:
                score = h[0]
                payload = h[1]
                if isinstance(payload, (list, tuple)) and len(payload) >= 2:
                    pid, title = payload[0], payload[1]
                else:
                    pid, title = str(payload), str(payload)
                docs.append({"score": score, "pid": pid, "title": title})
        return docs

    def query(self, query_text: str, top_k: Optional[int] = None) -> List[Dict]:
        k = top_k or self.top_k
        return self._cached_search(query_text.strip().lower(), k)

    def format_context(self, query_text: str, top_k: Optional[int] = None) -> str:
        docs = self.query(query_text, top_k)
        if not docs:
            return ""
        lines = []
        for i, d in enumerate(docs[:3], 1):
            title = d.get("title", d.get("pid", "doc"))
            snippet = str(d.get("abstract", d.get("text", "")))[:160]
            lines.append(f"[{i}] {title}: {snippet}")
        return "\n".join(lines)

    def enrich(self, finding: Dict) -> Dict:
        """Add RAG context to a sensor finding before the cortex decides."""
        text = finding.get("message", finding.get("description", finding.get("summary", "")))
        if not text:
            return finding
        enriched = dict(finding)
        enriched["rag_context"] = self.format_context(text)
        enriched["rag_latency_ms"] = self._last_query_ms
        return enriched
