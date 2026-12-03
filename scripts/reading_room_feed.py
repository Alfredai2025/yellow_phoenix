#!/usr/bin/env python3
"""Reading Room learning split-pipe — feeds shelved texts through the SAME
extraction + graph-seeding pattern droplets use (KnowledgeSeed). Manual,
one-shot, idempotent. Read-only from data/reading_room/texts/.
Never touches index/bench. Graph persists via rm.export_graph to
knowledge_graph.json after each run that seeds (the room's law; consumed by
thought_loop's idea prompt since cal-6, 2026-12-03)."""
import sys, json, os
from pathlib import Path

BASE = Path("/Users/mac/yellow_phoenix")
sys.path.insert(0, str(BASE))
sys.path.insert(0, str(BASE / "scripts"))

import closed_loop_reading_room as rm
from yp_autonomic.knowledge_seed import KnowledgeSeed

def _load_fed():
    if rm.FED_FILE.exists():
        d = json.loads(rm.FED_FILE.read_text())
        if isinstance(d, list):
            return {"extracted": d, "graph": []}
        return {"extracted": list(d.get("extracted", [])),
                "graph": list(d.get("graph", []))}
    return {"extracted": [], "graph": []}

def _save_fed(d):
    tmp = rm.FED_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(d, sort_keys=True))
    os.replace(tmp, rm.FED_FILE)

def _seed_text(ks, text):
    """Exact droplet seeding pattern (knowledge_seed.seed_from_droplets)."""
    before_e, before_r = len(ks.graph), sum(len(c) for e in ks.graph.values() for c in e["connections"].values())
    entities = ks.extract_entities(text)
    names = [e[0] for e in entities]
    for name, etype in entities:
        if name not in ks.graph:
            ks.graph[name] = {"type": etype, "connections": {}, "sources": 0, "first_seen": 0}
        ks.graph[name]["sources"] += 1
    relations = ks.extract_relations(text, names)
    added_r = 0
    for head, rel, tail in relations:
        if head in ks.graph and tail in ks.graph:
            if rel not in ks.graph[head]["connections"]:
                ks.graph[head]["connections"][rel] = set()
            if tail not in ks.graph[head]["connections"][rel]:
                ks.graph[head]["connections"][rel].add(tail)
                added_r += 1
    return len(ks.graph) - before_e, added_r, len(entities), len(relations)

def feed_graph() -> dict:
    ok, reason = rm.gate()
    if not ok:
        print(f"REFUSED: {reason}")
        return {"refused": reason}
    fed = _load_fed()
    todo = [r for r in rm._manifest_read() if r["pid"] not in fed["graph"]]
    summary = {"seeded": 0, "entities_added": 0, "relations_added": 0, "errors": 0,
               "fingerprints": 0}
    ks = KnowledgeSeed()
    loaded = rm.load_graph(ks)
    summary["graph_loaded"] = loaded
    for rec in todo:
        pid = rec["pid"]
        if rm.is_exam(pid):
            rm.audit("REFUSE_EXAM", pid=pid, reason="graph pipe")
            continue
        text_path = rm.TEXTS / f"{rm.safe_pid(pid)}.txt"
        if not text_path.exists():
            # 2026-12-03 (cal-6): a missing text (e.g. an optional self-seed
            # whose file was never shelved) is a SKIP, not an ERROR — meals
            # must be able to score CLEAN. Not marked fed: if the text shows
            # up later it is digested then.
            print(f"skip {pid}: text absent ({text_path.name}) — optional seed, not an error")
            rm.audit("SKIP", pid=pid, reason="text absent (optional seed not shelved)")
            continue
        try:
            text = text_path.read_text()
            de, dr, ne, nr = _seed_text(ks, text)
            fed["graph"].append(pid)
            summary["seeded"] += 1
            summary["entities_added"] += de
            summary["relations_added"] += dr
            rm.audit("SEED_GRAPH", pid=pid, entities_added=de, relations_added=dr,
                     entities_in_text=ne, relations_in_text=nr)
            fp = rm.encode_shelf_text(pid, text)
            if fp.get("ok"):
                summary["fingerprints"] += 1
        except Exception as e:
            rm._record_failure(f"seed {pid}: {e}")
            rm.audit("ERROR", pid=pid, reason=f"seed: {e}")
            summary["errors"] += 1
    _save_fed(fed)
    if summary["seeded"] > 0 or not rm.GRAPH_FILE.exists():
        summary["export"] = rm.export_graph(ks)
    summary["graph_entities"] = len(ks.graph)
    summary["graph_relations"] = sum(len(s) for e in ks.graph.values() for s in e["connections"].values())
    summary["breaker"] = rm.breaker_state().get("state")
    print(json.dumps(summary, indent=1))
    return summary

if __name__ == "__main__":
    feed_graph()
