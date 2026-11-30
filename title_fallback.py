# title_fallback.py — stub implementation
# Full implementation will be restored in a later build phase.


def build_title_index(titles):
    """Stub title index builder. Returns a dict mapping pid -> tokens."""
    return {pid: title.lower().split() for pid, title in titles.items()}


def title_fallback(query, title_map, title_index, top_k=10):
    """Stub keyword fallback on titles. Returns up to top_k matching pids."""
    if not title_index:
        return []
    query_terms = query.lower().split()
    scores = []
    for pid, terms in title_index.items():
        score = sum(1 for term in query_terms if term in terms)
        if score > 0:
            scores.append((score, pid))
    scores.sort(reverse=True)
    return [pid for _, pid in scores[:top_k]]
