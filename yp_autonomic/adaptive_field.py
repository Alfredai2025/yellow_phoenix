"""
MUSEUM — retired 2026-09-24 (chain Entry 760). R2 bipolar-field era.
Superseded by 512-bit ITQ + HNSW. Learning lives in PID + persisted
causal web (759) + knowledge graph (757-758). Do not revive without a
new design ruling. Feedback-collection habit is the only salvageable
part. (Design study: Desktop/adaptive_field_design_study.txt)
"""

import json
import time
from pathlib import Path
from typing import List, Dict, Optional


class AdaptiveField:
    def __init__(self, data_dir='data/adaptive'):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.feedback_file = self.data_dir / 'feedback.jsonl'
        self.weights_file = self.data_dir / 'field_weights.json'
        self.feedback_buffer = []
        self.field_weights = {}

        if self.weights_file.exists():
            try:
                with open(self.weights_file) as f:
                    self.field_weights = json.load(f)
            except Exception:
                self.field_weights = {}

    def log_feedback(self, query_text: str, cascade_candidates: List[int],
                     bipolar_top5: List[int], user_choice: Optional[int] = None):
        """Log a query-result pair for future training."""
        entry = {
            'timestamp': time.time(),
            'query': query_text,
            'candidates': cascade_candidates,
            'bipolar_top5': bipolar_top5,
            'user_choice': user_choice
        }
        self.feedback_buffer.append(entry)

        if len(self.feedback_buffer) >= 100:
            self._flush()

    def _flush(self):
        """Write feedback buffer to disk."""
        with open(self.feedback_file, 'a') as f:
            for entry in self.feedback_buffer:
                f.write(json.dumps(entry) + '\n')
        self.feedback_buffer = []

    def compute_weights(self):
        """
        Compute position weights from feedback.
        Positions that frequently appear in successful results get boosted.
        """
        pass

    def get_weight(self, position):
        """Get weight for a field position."""
        return self.field_weights.get(str(position), 1.0)

    def close(self):
        self._flush()
