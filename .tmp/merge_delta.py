# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Merge MATH_DELTA into the main math reference markdown."""

from pathlib import Path

ROOT = Path("/Users/mac/yellow_phoenix")
MAIN = ROOT / "docs" / "YP_v3.5_Math_Reference.md"
DELTA = ROOT / ".tmp" / "math_reference_delta.md"

main = MAIN.read_text(encoding="utf-8")
delta = DELTA.read_text(encoding="utf-8")

# Insert delta before "## 9. Putting It All Together"
marker = "## 9. Putting It All Together"
if marker not in main:
    raise SystemExit(f"Marker not found: {marker}")

idx = main.index(marker)
main = main[:idx] + delta + main[idx:]

# Renumber final sections
main = main.replace("## 9. Putting It All Together", "## 46. Putting It All Together")
main = main.replace("## 10. Appendix: Glossary", "## 47. Appendix: Glossary")

# Append new glossary terms
old_gloss_end = """| **Functor** | A structure-preserving map between retrieval categories. |

---"""

new_gloss_end = """| **Functor** | A structure-preserving map between retrieval categories. |
| **Trinity Cortex** | Decision and audit layer integrating predictors, court, and sandbox. |
| **TangentHypothesis** | A CGT conjecture injected into Trinity for validation. |
| **Shadow Validator** | Adversarial test harness that forces edge cases. |
| **Meta Review** | Search-quality grader (currently unwired to weights). |
| **Autopoiesis** | Self-patching mechanism gated by sandbox and soak tests. |
| **GFH** | Geometric Fractal Hash / resonant-field dual-mode index. |
| **Semantic Bypass** | Keyword/short-query fast path that skips embedding. |
| **Dynamic Prefix Filter** | Top-5% bucket selection for 20x speedup. |
| **ISM** | Inverted Slot Map hash index. |
| **SAH** | Strip AI Harvest semantic beacon index. |
| **Spectral Drift** | Eigenvector-based distribution drift detection. |
| **Proof-of-Life** | Cryptographic audit chain with SHA-256 linking. |
| **Flat Array ISM** | O(1) target hash index with checksum and audit. |
| **Mirror Mesh** | Distributed geometric brain with swarm consensus. |

---"""

if old_gloss_end not in main:
    raise SystemExit("Glossary end marker not found")

main = main.replace(old_gloss_end, new_gloss_end)

MAIN.write_text(main, encoding="utf-8")
print(f"Merged. New size: {MAIN.stat().st_size / 1024:.1f} KB")
