# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

"""5-minute CGT soak test. Lightweight: only exercises Trinity trace + rerank."""
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import time
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("yp.cgt_soak")

QUERIES = [
    "machine learning",
    "neural networks",
    "attention mechanism",
    "graph neural network",
    "reinforcement learning",
    "test query",
    "debug session",
    "random walk",
    "emergency shutdown",
    "natural language processing",
]

from yp_bridge import RustBridge
from cgt_rerank import cgt_boost

logger.info("CGT soak starting for 240 seconds")
bridge = RustBridge()
candidates = [(0.9, 1, "Paper A"), (0.85, 2, "Paper B"), (0.8, 3, "Paper C"),
              (0.75, 4, "Paper D"), (0.7, 5, "Paper E")]

start = time.time()
errors = 0
iterations = 0
while time.time() - start < 240:
    try:
        qid = iterations % 1000
        trace = bridge._fetch_trinity_trace(qid)
        query = QUERIES[iterations % len(QUERIES)]
        boosted = cgt_boost(candidates, query, trinity_trace=trace)
        assert len(boosted) == len(candidates)
        iterations += 1
        if iterations % 100 == 0:
            elapsed = time.time() - start
            logger.info("CGT soak: %d iterations, %d errors, %.1fs", iterations, errors, elapsed)
    except Exception as e:
        errors += 1
        logger.exception("CGT soak error: %s", e)
        if errors > 10:
            logger.error("Too many errors, aborting soak")
            sys.exit(1)
    time.sleep(0.01)

elapsed = time.time() - start
logger.info("CGT soak complete: %d iterations, %d errors in %.1fs", iterations, errors, elapsed)
if errors > 0:
    sys.exit(1)
