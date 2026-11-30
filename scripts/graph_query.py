#!/usr/bin/env python3
"""graph_query — the knowledge graph's first real consumer.
Usage: graph_query.py entities | related <name> | paper <pid>"""
import sys, json
from pathlib import Path

BASE = Path("/Users/mac/yellow_phoenix")
GRAPH = BASE / "data/reading_room/knowledge_graph.json"
NEIGH = BASE / "data/reading_room/neighbors.jsonl"

def main():
    if len(sys.argv) < 2:
        print(__doc__); return 1
    verb = sys.argv[1]
    if verb == "entities":
        data = json.loads(GRAPH.read_text()) if GRAPH.exists() else {"entities": {}}
        for name, e in sorted(data["entities"].items()):
            print(f"  {name} ({e['kind']}, sources={e['sources']}, rels={sum(len(v) for v in e['relations'].values())})")
        print(f"total: {len(data['entities'])}")
    elif verb == "related" and len(sys.argv) > 2:
        name = sys.argv[2]
        data = json.loads(GRAPH.read_text()) if GRAPH.exists() else {"entities": {}}
        e = data["entities"].get(name)
        if not e:
            print(f"entity not found: {name}"); return 1
        for rel, tails in e["relations"].items():
            print(f"  {name} -[{rel}]-> {', '.join(tails)}")
        if not e["relations"]:
            print(f"  (no relations recorded for {name})")
    elif verb == "paper" and len(sys.argv) > 2:
        pid = sys.argv[2]
        for line in open(NEIGH):
            rec = json.loads(line)
            if rec["pid"] == pid:
                for n in rec["neighbors"]:
                    print(f"  hamming {n['hamming']:>4}  heart_id {n['heart_id']}")
                return 0
        print(f"no neighbors for {pid}"); return 1
    else:
        print(__doc__); return 1
    return 0

if __name__ == "__main__":
    sys.exit(main())
