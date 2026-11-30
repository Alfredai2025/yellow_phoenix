#!/usr/bin/env python3
"""
knowledge_seed.py — Seed knowledge graph from droplet gold books

Extracts entities (methods, datasets, concepts) and relationships from
droplet text. Seeds the graph before autopoiesis starts learning from
the noisy stream.

Run ONCE at boot.
"""

import json
import re
from pathlib import Path
from typing import Dict, List, Set, Tuple

DROPLET_META = Path("/Users/mac/yellow_phoenix/data/droplets_metadata.jsonl")


class KnowledgeSeed:
    """
    Extracts structured knowledge from droplet text and seeds the
    autopoiesis knowledge graph.
    """

    METHOD_PATTERNS = [
        r'\b(Transformer|BERT|GPT|ResNet|VGG|LSTM|GRU|CNN|RNN|GAN)\b',
        r'\b(Adam|SGD|RMSprop|Adagrad|AdamW)\b',
        r'\b(Dropout|BatchNorm|LayerNorm|Attention|Self-Attention)\b',
    ]

    DATASET_PATTERNS = [
        r'\b(ImageNet|CIFAR-10|CIFAR-100|MNIST|COCO|WikiText|GLUE|SQuAD)\b',
    ]

    CONCEPT_PATTERNS = [
        r'\b(overfitting|underfitting|regularization|generalization)\b',
        r'\b(gradient descent|backpropagation|fine-tuning|pre-training)\b',
        r'\b(zero-shot|few-shot|transfer learning|domain adaptation)\b',
    ]

    RELATION_PATTERNS = [
        (r'(\w+)\s+(?:uses?|employs?|adopts?|based on)\s+(\w+)', "uses"),
        (r'(\w+)\s+(?:outperforms?|beats?|surpasses?)\s+(\w+)', "outperforms"),
        (r'(\w+)\s+(?:extends?|builds? upon|improves?)\s+(\w+)', "extends"),
    ]

    def __init__(self):
        self.graph: Dict[str, Dict] = {}
        self.seeded = False

    def extract_entities(self, text: str) -> List[Tuple[str, str]]:
        """Extract (entity, type) from text."""
        entities = []

        for pattern in self.METHOD_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append((match.group(1).lower(), "method"))

        for pattern in self.DATASET_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append((match.group(1).lower(), "dataset"))

        for pattern in self.CONCEPT_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                entities.append((match.group(1).lower(), "concept"))

        return entities

    def extract_relations(self, text: str, entities: List[str]) -> List[Tuple[str, str, str]]:
        """Extract (head, relation, tail) from text."""
        relations = []

        for pattern, rel_type in self.RELATION_PATTERNS:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                head = match.group(1).lower()
                tail = match.group(2).lower()
                if head in entities and tail in entities:
                    relations.append((head, rel_type, tail))

        return relations

    def seed_from_droplets(self, max_papers: int = 10000):
        """Read droplet metadata and seed the knowledge graph."""
        if not DROPLET_META.exists():
            print(f"[KnowledgeSeed] Droplet metadata not found: {DROPLET_META}")
            return

        print("[KnowledgeSeed] Seeding from droplets...")
        count = 0

        with open(DROPLET_META) as f:
            for line in f:
                if count >= max_papers:
                    break

                try:
                    data = json.loads(line.strip())
                    text = data.get("title", "") + " " + data.get("abstract", "")
                except Exception:
                    continue

                entities = self.extract_entities(text)
                entity_names = [e[0] for e in entities]

                for name, etype in entities:
                    if name not in self.graph:
                        self.graph[name] = {
                            "type": etype,
                            "connections": {},
                            "sources": 0,
                            "first_seen": count,
                        }
                    self.graph[name]["sources"] += 1

                relations = self.extract_relations(text, entity_names)
                for head, rel, tail in relations:
                    if head in self.graph and tail in self.graph:
                        if rel not in self.graph[head]["connections"]:
                            self.graph[head]["connections"][rel] = set()
                        self.graph[head]["connections"][rel].add(tail)

                count += 1
                if count % 1000 == 0:
                    print(f"  Processed {count} droplets...")

        self.seeded = True
        print(f"[KnowledgeSeed] Seeded {len(self.graph)} entities from {count} droplets")

    def get_entity(self, name: str) -> Dict:
        """Lookup entity in graph."""
        return self.graph.get(name.lower(), {})

    def get_related(self, name: str, relation: str) -> Set[str]:
        """Get entities related by a specific relation."""
        node = self.graph.get(name.lower(), {})
        return node.get("connections", {}).get(relation, set())

    def export_for_autopoiesis(self) -> Dict:
        """Export graph in format consumable by autopoiesis."""
        return {
            "seeded": self.seeded,
            "entity_count": len(self.graph),
            "top_entities": sorted(
                self.graph.items(),
                key=lambda x: x[1]["sources"],
                reverse=True,
            )[:50],
        }


# =============================================================================
# WIRING: Call once at YP startup
# =============================================================================


def seed_knowledge_graph():
    """Call this in YP __init__ or startup sequence."""
    seed = KnowledgeSeed()
    seed.seed_from_droplets(max_papers=10000)

    graph_data = seed.export_for_autopoiesis()

    output = Path("/Users/mac/yellow_phoenix/data/knowledge_seed.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, 'w') as f:
        json.dump(graph_data, f, indent=2, default=list)

    print(f"[KnowledgeSeed] Exported to {output}")
    return seed


if __name__ == "__main__":
    seed_knowledge_graph()
