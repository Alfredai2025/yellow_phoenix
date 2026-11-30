## Executive Summary

CGT v2 suffers from a critical architectural flaw: **generated operators never see candidate hashes**, so they score the query against itself. Validation is a stub, deployment has no human gates, and the live path has no safe integration point. The fixes below replace the operator ABI, add a rigorous FAISS‑based validation harness, enforce a 5‑state activation workflow, and insert a feature‑flagged ensemble into `yp_engine.py` without breaking the existing cascade. All changes are concrete, measurable, and avoid loose “isomorphism” claims—every operator is judged by Recall@k against an IndexFlatIP oracle and latency on the real 13k corpus.

---

## 1. Corrected Operator Signature and Rust ABI

**Problem:** Operators receive only the query and compute a self‑similarity (e.g., `popcount(query)`, `query * query`). They never touch candidate hashes.

**Fix:** Define a standard Rust trait that **requires** both query and candidate data. Generate every operator against this trait. Expose a C‑compatible FFI symbol that the Python engine can call safely.

### Rust trait (`cgt_v2/operator_trait.rs`)

```rust
/// Every CGT operator must implement this trait.
pub trait CgtOperator: Send + Sync {
    /// Score a batch of candidate ITQ hashes against a single query hash.
    /// `query_hash`: 64 bytes (512 bits)
    /// `candidate_hashes`: flat array of `num_candidates * 64` bytes
    /// Returns `num_candidates` scores; higher = more similar.
    fn score_hashes(
        &self,
        query_hash: &[u8; 64],
        candidate_hashes: &[u8],
        num_candidates: usize,
    ) -> Vec<f32>;

    /// Optional: score using full MiniLM embeddings (384‑dim).
    fn score_embeddings(
        &self,
        query_embed: &[f32; 384],
        candidate_embeds: &[f32],
        num_candidates: usize,
    ) -> Vec<f32> {
        // default: fall back to hash scoring (or panic if unsupported)
        unimplemented!("Embedding scoring not supported by this operator")
    }
}
```

### Generated FFI symbol (template in `phase6_codegen.py`)

Every generated operator `.so` must export:

```rust
#[no_mangle]
pub extern "C" fn cgt_score(
    query_ptr: *const u8,
    query_len: usize,
    candidates_ptr: *const u8,
    candidates_len: usize,
    scores_ptr: *mut f32,
    num_candidates: usize,
) -> i32 {
    // 1. Validate lengths
    if query_len != 64 || candidates_len != 64 * num_candidates {
        return -1; // error code
    }
    // 2. Reconstruct slices
    let query = unsafe { &*(query_ptr as *const [u8; 64]) };
    let candidates = unsafe { std::slice::from_raw_parts(candidates_ptr, candidates_len) };
    let scores = unsafe { std::slice::from_raw_parts_mut(scores_ptr, num_candidates) };
    // 3. Delegate to the operator (which is a global static or passed via context)
    let result = OPERATOR.score_hashes(query, candidates, num_candidates);
    scores.copy_from_slice(&result);
    0 // success
}
```

**Code generation change:** `phase6_codegen.py` must replace any self‑referencing logic with a call that uses both `query` and `candidates`. The SIMD generator (`steal_5`) templates must be updated accordingly.

### Python FFI wrapper (`cgt_v2/cgt_ensemble.py`)

```python
import ctypes
import numpy as np

class CgtOperatorWrapper:
    def __init__(self, lib_path: str):
        self.lib = ctypes.CDLL(lib_path)
        self.lib.cgt_score.argtypes = [
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_ubyte), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
        ]
        self.lib.cgt_score.restype = ctypes.c_int

    def score(self, query_hash: np.ndarray, candidate_hashes: np.ndarray) -> np.ndarray:
        """query_hash: shape (64,) uint8; candidate_hashes: (N, 64) uint8 → (N,) float32"""
        n = len(candidate_hashes)
        scores = np.empty(n, dtype=np.float32)
        ret = self.lib.cgt_score(
            query_hash.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), 64,
            candidate_hashes.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)), 64 * n,
            scores.ctypes.data_as(ctypes.POINTER(ctypes.c_float)), n,
        )
        if ret != 0:
            raise RuntimeError("cgt_score failed")
        return scores
```

---

## 2. Real Validation Harness (`cgt_v2/validation_harness.py`)

**Purpose:** Measure Recall@k and latency of any operator against the FAISS‑embedding oracle on the full 13k corpus. Replace the stub `validate_operator.py`.

### Harness design

1. **Load corpus:** Use `YPEngine` or directly load `paper_embeddings.npy` (13k×384) and `paper_hashes.npy` (13k×64). Normalize embeddings for IP.
2. **Build oracle:** `faiss.IndexFlatIP(384)` with all embeddings. This gives the true semantic top‑k.
3. **Test queries:** Randomly select 1000 paper indices (or use a fixed leave‑one‑out split). For each query:
   - Oracle top‑100: `index.search(query_embed.reshape(1,-1), 100)` → true IDs and similarities.
   - Operator scoring: call `operator.score(query_hash, all_candidate_hashes)` (or a subset if too slow). Sort by score descending.
   - Compute `recall@k` = |true top‑k ∩ operator top‑k| / k, for k ∈ {1,5,10,100}.
   - Latency: time the `operator.score` call (including FFI overhead), averaged over 10 warm‑up runs.
4. **Baseline:** Compute the same metrics using Hamming distance on hashes (the current fast scan). Also measure MiniLM rerank latency/recall for reference.
5. **Report:** Print a table and save JSON.

### Skeleton

```python
import numpy as np
import faiss
import time
from cgt_ensemble import CgtOperatorWrapper

def evaluate_operator(op_wrapper, corpus_hashes, corpus_embeds, test_indices, k_list=[1,5,10,100]):
    index = faiss.IndexFlatIP(384)
    index.add(corpus_embeds)
    recalls = {k: [] for k in k_list}
    latencies = []
    for q_idx in test_indices:
        q_emb = corpus_embeds[q_idx]
        q_hash = corpus_hashes[q_idx]
        # Oracle
        _, true_ids = index.search(q_emb.reshape(1,-1), max(k_list))
        true_set = set(true_ids[0])
        # Operator
        t0 = time.perf_counter()
        scores = op_wrapper.score(q_hash, corpus_hashes)
        t1 = time.perf_counter()
        latencies.append(t1 - t0)
        op_top = np.argsort(scores)[::-1][:max(k_list)]
        for k in k_list:
            inter = len(set(op_top[:k]) & set(true_ids[0][:k]))
            recalls[k].append(inter / k)
    return {k: np.mean(recalls[k]) for k in k_list}, np.mean(latencies)

# Usage: python validation_harness.py --op_id my_op --lib build/my_op.so
```

**Adversarial addition:** Include queries with all‑zero hashes, random hashes, and extreme embedding norms. Assert no NaN/inf scores and that latency remains bounded.

---

## 3. Safe Activation Workflow

**Problem:** `daemon_processor` marks operators `active` immediately after build; `autonomous_daemon` auto‑commits without human review.

**Fix:** Implement a 5‑state machine enforced in the operator lifecycle manager. No code path may jump directly to `active`.

### States

- **dormant** – exists in registry, not built/loaded.
- **shadow** – built, loaded into engine, scores are logged but **not used** for retrieval. Metrics collected.
- **human_approve** – shadow metrics meet thresholds (e.g., R@10 ≥ 0.8, p50 latency ≤ 5 ms). A human signs off.
- **canary** – serves 1% of live traffic; real‑time monitoring with auto‑rollback to shadow if metrics degrade.
- **active** – full traffic.

### Enforcement points

1. **`operator_registry.json`**: add `"state": "dormant"` field.
2. **`daemon_processor.py` (build step)**: on success, set state to `shadow`, deploy `.so`, and log. **Never** set `active`.
3. **`operator_lifecycle.py`** (new): `OperatorManager` class that loads operators according to state. Exposes `promote(op_id, new_state)` which requires a human confirmation token (read from stdin or a signed file).
4. **`yp_engine.py`**: only uses operators with state `canary` or `active`. For `canary`, randomly select 1% of requests (based on query hash or user session) to use the operator; the rest use the default path.
5. **Monitoring**: a background thread in `OperatorManager` computes rolling R@10 and latency from shadow/canary logs. If an active operator drops below threshold, it automatically reverts to `shadow` and pages a human.

### Code snippet (lifecycle)

```python
class OperatorManager:
    VALID_TRANSITIONS = {
        'dormant': ['shadow'],
        'shadow': ['human_approve', 'dormant'],
        'human_approve': ['canary', 'shadow'],
        'canary': ['active', 'shadow'],
        'active': ['shadow'],
    }

    def promote(self, op_id: str, new_state: str, human_token: str = None):
        if new_state not in self.VALID_TRANSITIONS.get(self.registry[op_id]['state'], []):
            raise ValueError(f"Illegal transition")
        if new_state in ('human_approve', 'canary', 'active'):
            if not self._verify_human(human_token):
                raise PermissionError("Human approval required")
        self.registry[op_id]['state'] = new_state
        self._save_registry()
```

**Remove** all auto‑commit logic from `autonomous_daemon.py`; it becomes a simple scheduler that triggers builds and sets `shadow`.

---

## 4. Integrate CGT Ensemble into `yp_engine.py`

**Goal:** Allow active CGT operators to rerank candidates **without modifying the existing cascade’s fallback logic**.

### Integration point

After the Hamming scan (or cache hit) we have a list of candidate IDs. Before the expensive MiniLM rerank, we can insert a CGT rerank step that re‑scores the candidates using the operator and returns a re‑ordered list. If the CGT step fails, times out, or is disabled, the original path is untouched.

### Implementation

Add a feature flag `YP_USE_CGT=1` (env var). In `YPEngine.__init__`, conditionally load `CgtEnsemble`:

```python
class CgtEnsemble:
    def __init__(self, operator_manager):
        self.ops = [op for op in operator_manager.get_active_or_canary() if op.supports_hashes]
    def rerank(self, query_embed, query_hash, candidate_ids, top_k):
        # fetch candidate hashes from corpus
        cand_hashes = self.corpus_hashes[candidate_ids]
        scores = np.zeros(len(candidate_ids))
        for op in self.ops:
            scores += op.score(query_hash, cand_hashes)  # simple ensemble sum
        order = np.argsort(scores)[::-1][:top_k]
        return candidate_ids[order]
```

In `yp_engine.py` search method:

```python
if self.cgt_ensemble is not None:
    try:
        candidates = self.cgt_ensemble.rerank(query_embed, query_hash, candidates, top_k=initial_top_k)
    except Exception as e:
        logger.warning(f"CGT rerank failed, falling back: {e}")
        # continue with original candidates
```

**Safety:** The ensemble is only invoked if `YP_USE_CGT=1` **and** there is at least one active/canary operator. The original Hamming→spectral→geometric→MiniLM path remains the default. Latency budget: if CGT adds >2 ms p50, it is automatically disabled (monitored by `OperatorManager`).

---

## 5. Other High‑Impact Improvements

### Code structure & daemon consolidation

Merge `daemon_generator.py`, `daemon_processor.py`, `autonomous_daemon.py`, `scanner_daemon.py`, `combination_scanner.py` into a single **`cgt_daemon.py`** with subcommands:

```
python cgt_daemon.py generate  – run theorem→code generation
python cgt_daemon.py build     – compile and set shadow
python cgt_daemon.py validate  – run validation harness
python cgt_daemon.py approve   – human promotion
python cgt_daemon.py cleanup   – remove stale operators
```

### State cleanup

`cleanup` subcommand:
- For each operator in registry, verify the `.so` exists and can be loaded.
- Run a quick smoke test (score 100 random pairs, check no NaN).
- If an operator fails, mark it `dormant` and archive its files.

### Hardcoded API key

Remove from `phase6_codegen.py`. Use `config.yaml`:

```yaml
openai_api_key: "env:OPENAI_API_KEY"
```

All code reads via `os.getenv` or a `config` object.

### Fix `phase6_codegen.py` timeout

Wrap the generation call in a `subprocess.run(..., timeout=60)`. If it times out, log the failure and move on; do not block the daemon.

### Combination engine

Rewrite `combination_engine.py` to use the validation harness: it should measure the actual recall/latency tradeoff of the ensemble vs. baseline on the 13k corpus, not just noise.

### Dormant feature safety

- Only operators in `shadow` or above are loaded into memory.
- The build sandbox: run `cargo build` inside a temporary Docker container with no network, limited CPU/memory, and read‑only access to the source tree.

### README

Update to reflect current capabilities: `YPEngine` **does** have `encode` and `get_hash`; remove the incorrect claim. Document the new activation workflow and how to run validation.

---

## 6. Minimal File Manifest

### Create

| File | Purpose |
|------|---------|
| `cgt_v2/operator_trait.rs` | Standard Rust trait + FFI template |
| `cgt_v2/validation_harness.py` | FAISS‑oracle recall/latency benchmark |
| `cgt_v2/operator_lifecycle.py` | State machine, promotion, monitoring |
| `cgt_v2/cgt_ensemble.py` | Python wrapper for operator FFI + ensemble logic |
| `cgt_v2/config.yaml` | Central config (API keys, thresholds, paths) |
| `cgt_v2/approve_operator.py` | CLI for human approval token |

### Modify

| File | Changes |
|------|---------|
| `cgt_v2/cgt_engine_v2.py` | Integrate lifecycle, load only shadow+ operators, use config |
| `cgt_v2/phase6_codegen.py` | Fix timeout, remove hardcoded key, force candidate input in generated code |
| `cgt_v2/daemon_processor.py` | Build → `shadow`, never `active` |
| `cgt_v2/autonomous_daemon.py` | Disable auto‑commit; delegate to `cgt_daemon.py` |
| `yp_engine.py` | Add `CgtEnsemble` rerank step behind `YP_USE_CGT` flag |
| `cgt_v2/combination_engine.py` | Use validation harness for real speedup/accuracy measurement |
| `cgt_v2/README.md` | Correct claims, document new workflow |

### Remove / Consolidate

- Merge the five daemon scripts into `cgt_v2/cgt_daemon.py`.
- Delete duplicate/stale operators from registry and `build/`.

---

## Next Steps

1. Implement `operator_trait.rs` and update `phase6_codegen.py` templates.
2. Write `validation_harness.py` and run it on all existing operators—expect near‑zero recall, confirming the self‑scoring bug.
3. Refactor daemons into `cgt_daemon.py` and wire the lifecycle.
4. Add the feature‑flagged ensemble to `yp_engine.py` and test with a manually‑fixed “Hamming distance” operator to verify the integration.
5. Once the loop is closed, the system can safely evolve operators with measurable, gated progress.