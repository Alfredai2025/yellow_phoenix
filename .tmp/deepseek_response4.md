## 1. Replace the Hopfield operator with Local Consensus Rerank

### Why the classical Hopfield failed
With 13,166 patterns of 512 bits, the Hebbian outer‑product weight matrix is massively oversaturated (capacity ≈ 0.14 × 512 ≈ 71 patterns). The recall@10 of ~0.002 is expected.  
We need an associative‑memory idea that actually works at this scale.

### Chosen approach: Local Consensus Rerank
- **Step 1** – Score all candidates by Hamming distance to the query.
- **Step 2** – Select the top‑*K* candidates (those with smallest distance).
- **Step 3** – Build a “consensus hash” by bitwise majority vote over those *K* hashes.
- **Step 4** – Re‑score **all** candidates by Hamming distance to the consensus hash, converting distance to a similarity score (higher = better).

This is a classic associative‑memory heuristic: the consensus hash acts as a noise‑reduced prototype of the query’s neighbourhood. It is purely online, requires no preprocessing, and fits the existing `CgtScoreOperator` trait perfectly.

### Rust implementation
Create `src/cgt_score/local_consensus.rs`:

```rust
// src/cgt_score/local_consensus.rs

/// Operator that reranks candidates by their distance to a local consensus hash.
pub struct LocalConsensus {
    /// Number of top candidates used to form the consensus.
    pub k: usize,
}

impl LocalConsensus {
    pub fn new(k: usize) -> Self {
        Self { k }
    }

    /// Compute Hamming distance between two 64‑byte (512‑bit) hashes.
    fn hamming_distance(a: &[u8; 64], b: &[u8; 64]) -> u32 {
        let mut dist = 0u32;
        for i in 0..8 {
            let a_chunk = u64::from_le_bytes(a[i*8..(i+1)*8].try_into().unwrap());
            let b_chunk = u64::from_le_bytes(b[i*8..(i+1)*8].try_into().unwrap());
            dist += (a_chunk ^ b_chunk).count_ones();
        }
        dist
    }

    /// Convert a Hamming distance to a similarity score in [0.0, 512.0].
    fn distance_to_score(d: u32) -> f32 {
        512.0 - d as f32
    }
}

impl super::CgtScoreOperator for LocalConsensus {
    fn score(&self, query: &[u8; 64], candidates: &[u8], scores: &mut [f32]) -> Result<(), &'static str> {
        let num_candidates = scores.len();
        if candidates.len() != num_candidates * 64 {
            return Err("candidates slice length mismatch");
        }

        // 1. Initial Hamming distances to query
        let mut dists: Vec<(u32, usize)> = (0..num_candidates)
            .map(|i| {
                let cand_hash: &[u8; 64] = candidates[i*64..(i+1)*64].try_into().unwrap();
                (Self::hamming_distance(query, cand_hash), i)
            })
            .collect();

        // 2. Find top-K (smallest distance)
        let k = self.k.min(num_candidates);
        dists.select_nth_unstable(k - 1); // partial sort: first k are the smallest
        let top_k: Vec<&[u8; 64]> = dists[..k]
            .iter()
            .map(|&(_, idx)| {
                candidates[idx*64..(idx+1)*64].try_into().unwrap()
            })
            .collect();

        // 3. Bitwise majority consensus over the top-K hashes
        let mut consensus = [0u8; 64];
        for byte_idx in 0..64 {
            let mut ones = 0u32;
            for hash in &top_k {
                ones += hash[byte_idx].count_ones();
            }
            // majority threshold: > (k * 8) / 2   (since we are counting bits across all k hashes for this byte)
            // Actually we need per‑bit majority, not per‑byte. Let's do per‑bit properly.
            // We'll recompute consensus bit‑by‑bit.
        }
        // Better: bitwise majority explicitly
        let mut consensus = [0u8; 64];
        for bit in 0..512 {
            let byte_idx = bit / 8;
            let bit_mask = 1u8 << (bit % 8);
            let mut ones = 0usize;
            for hash in &top_k {
                if hash[byte_idx] & bit_mask != 0 {
                    ones += 1;
                }
            }
            if ones > k / 2 {
                consensus[byte_idx] |= bit_mask;
            }
        }

        // 4. Re‑score all candidates by distance to consensus
        for i in 0..num_candidates {
            let cand_hash: &[u8; 64] = candidates[i*64..(i+1)*64].try_into().unwrap();
            let d = Self::hamming_distance(&consensus, cand_hash);
            scores[i] = Self::distance_to_score(d);
        }

        Ok(())
    }
}
```

**Note:** The bitwise majority loop is O(512 * K) per query, which is negligible for K ≤ 100 and 13k queries. The initial distance computation is O(13k * 512) – already fast enough.

### Registration in `src/cgt_score.rs`
Add the module and a new variant to the operator enum (assumed existing pattern):

```rust
// src/cgt_score.rs
pub mod local_consensus;

pub enum CgtScoreOperator {
    Hamming,
    FisherWeightedHamming { weights: Vec<f32> },
    PrefixWeightedHamming { prefix_len: usize },
    LocalConsensus { k: usize },
    // ... other variants
}

impl CgtScoreOperator {
    pub fn score(&self, query: &[u8; 64], candidates: &[u8], scores: &mut [f32]) -> Result<(), &'static str> {
        match self {
            // ...
            Self::LocalConsensus { k } => {
                let op = local_consensus::LocalConsensus::new(*k);
                op.score(query, candidates, scores)
            }
        }
    }
}
```

In the Python side (e.g., `cgt_v2/operator_registry.py`), register it as `"local_consensus"` with default `k=100`, status `"shadow"`. No offline preprocessing needed.

---

## 2. Compile‑fix loop for auto‑generated operators

### Goal
When `auto_codegen.py` calls the LLM to produce a `score_body`, the generated Rust often contains type errors (e.g., `f64` instead of `f32`). We want an automatic retry loop that feeds compilation errors back to the model until the code compiles or a limit is reached.

### Python function `compile_fix_score_body`

Place this in `cgt_v2/auto_codegen.py` (or a new `cgt_v2/codegen_utils.py`).

```python
# cgt_v2/auto_codegen.py (additions)

import subprocess
import re
import tempfile
import os
from pathlib import Path

def compile_fix_score_body(
    body: str,
    theorem_a: str,   # e.g., "Hamming distance is a metric"
    theorem_b: str,   # e.g., "Score should be high for similar hashes"
    max_retries: int = 3,
    operator_name: str = "auto_gen_temp",
) -> str | None:
    """
    Attempts to make the generated Rust score_body compile.
    Returns the corrected code (as a string) if successful, else None.
    """
    # The body is the content of the score function, e.g.:
    # fn score_body(query: &[u8; 64], candidates: &[u8], scores: &mut [f32]) -> Result<(), &'static str> {
    #     ...
    # }
    # We need to embed it in a minimal compilable Rust file.
    # Assuming the project uses a specific template for operators.
    # We'll create a temporary file inside the workspace.

    workspace_root = Path(__file__).parent.parent   # adjust to your repo root
    operators_dir = workspace_root / "src" / "cgt_score" / "operators"
    operators_dir.mkdir(exist_ok=True)

    temp_file = operators_dir / f"{operator_name}.rs"

    # Build a minimal module file that includes the body.
    # The exact wrapper depends on your project structure.
    # Here we assume the operator module needs:
    # use super::CgtScoreOperator; (if needed) and the function.
    wrapper = f"""
// Temporary auto-generated operator
use super::CgtScoreOperator;

pub struct AutoGenOp;

impl CgtScoreOperator for AutoGenOp {{
    fn score(&self, query: &[u8; 64], candidates: &[u8], scores: &mut [f32]) -> Result<(), &'static str> {{
        {body}
    }}
}}
"""

    current_code = body
    for attempt in range(max_retries + 1):
        # Write the current code to the temp file
        temp_file.write_text(wrapper)

        # Run cargo check
        cmd = ["cargo", "check", "--features", "cgt_score"]
        result = subprocess.run(
            cmd,
            cwd=workspace_root,
            capture_output=True,
            text=True,
        )

        if result.returncode == 0:
            # Success! Return the (possibly fixed) body.
            # We need to extract just the body from the wrapper.
            # Since we only modify the body, we can return current_code.
            return current_code

        # Compilation failed – parse errors
        stderr = result.stderr
        errors = extract_relevant_errors(stderr)
        if attempt == max_retries:
            print(f"Compile-fix failed after {max_retries} retries.")
            return None

        # Prepare prompt for the LLM
        prompt = f"""
The following Rust code for a CGT score operator failed to compile.

Code:
```rust
{current_code}
```

Compiler errors:
```
{errors}
```

Please fix the code so it compiles successfully. The function must have the exact signature:
fn score_body(query: &[u8; 64], candidates: &[u8], scores: &mut [f32]) -> Result<(), &'static str>;

Return ONLY the corrected function body (the code inside the function) in a Rust code block. Do not include the function signature or any other text.
"""
        # Call DeepSeek (or your LLM interface) – adjust to your actual API.
        from .llm_client import complete  # hypothetical
        response = complete(prompt)

        # Extract code block
        new_body = extract_rust_code_block(response)
        if new_body is None:
            print("Failed to extract code from LLM response.")
            return None
        current_code = new_body

    return None


def extract_relevant_errors(stderr: str) -> str:
    """Keep only lines that indicate errors (ignore warnings)."""
    lines = stderr.splitlines()
    error_lines = [l for l in lines if "error" in l.lower() and not l.strip().startswith("warning")]
    return "\n".join(error_lines[-40:])  # limit length to avoid token overflow


def extract_rust_code_block(text: str) -> str | None:
    """Extract the first Rust code block from a markdown response."""
    pattern = r"```rust\s*\n(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    # fallback: try any code block
    pattern = r"```\s*\n(.*?)```"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None
```

### Integration into `phase6_codegen.generate_score_operator()`

Modify the existing generation function:

```python
# cgt_v2/phase6_codegen.py

def generate_score_operator(theorem_a: str, theorem_b: str) -> dict:
    # ... existing LLM call to get initial body ...
    initial_body = llm_generate(...)

    # New compile-fix loop
    fixed_body = compile_fix_score_body(
        body=initial_body,
        theorem_a=theorem_a,
        theorem_b=theorem_b,
        max_retries=3,
        operator_name="auto_op_<unique_id>",
    )

    if fixed_body is None:
        logger.error("Auto-generated operator failed to compile. Skipping.")
        return None

    # Write the final operator file using the fixed body
    write_operator_file(fixed_body, ...)
    # Register as shadow
    register_operator(name, status="shadow")
    return operator_metadata
```

### Integration into `cgt_daemon.py generate`

The daemon’s `generate` command already calls `phase6_codegen.generate_score_operator()`. With the above change, the fix loop runs automatically. Ensure that the daemon logs the number of retries and final outcome.

---

## 3. Lightweight paraphrase adversarial queries (optional)

### Goal
Perturb original queries to simulate paraphrase, then test if CGT operators still retrieve the same relevant papers. No external translation model.

### Implementation in `validation_harness.py`

Add a small synonym dictionary and perturbation functions:

```python
# validation_harness.py

import random
import re

# Tiny synonym dictionary (word -> [synonyms])
SYNONYMS = {
    "learn": ["study", "acquire", "grasp"],
    "model": ["framework", "architecture", "system"],
    "data": ["information", "dataset", "corpus"],
    "fast": ["quick", "rapid", "speedy"],
    "accurate": ["precise", "exact", "correct"],
    "search": ["retrieval", "lookup", "query"],
    "large": ["big", "huge", "massive"],
    "small": ["tiny", "little", "compact"],
    # ... add ~50 common terms from your domain
}

def perturb_text(text: str, strategy: str = "random") -> str:
    """
    Apply a random perturbation to the input text.
    Strategies: 'delete', 'synonym', 'swap', 'punctuation', 'random' (picks one).
    """
    words = text.split()
    if not words:
        return text

    if strategy == "random":
        strategy = random.choice(["delete", "synonym", "swap", "punctuation"])

    if strategy == "delete":
        # Randomly delete each word with probability 0.2
        new_words = [w for w in words if random.random() > 0.2]
        if not new_words:
            new_words = words  # avoid empty
        return " ".join(new_words)

    elif strategy == "synonym":
        # Replace up to 30% of words with a synonym if available
        new_words = []
        for w in words:
            if random.random() < 0.3 and w.lower() in SYNONYMS:
                new_words.append(random.choice(SYNONYMS[w.lower()]))
            else:
                new_words.append(w)
        return " ".join(new_words)

    elif strategy == "swap":
        # Swap two adjacent words at a random position
        if len(words) >= 2:
            i = random.randint(0, len(words)-2)
            words[i], words[i+1] = words[i+1], words[i]
        return " ".join(words)

    elif strategy == "punctuation":
        # Insert a random punctuation mark at a random position
        punct = random.choice([".", ",", ";", ":", "!", "?"])
        if len(words) > 1:
            pos = random.randint(1, len(words)-1)
            words.insert(pos, punct)
        return " ".join(words)

    return text


def generate_paraphrase_queries(original_query: str, num_variants: int = 5) -> list[str]:
    """Return a list of perturbed versions of the original query."""
    variants = []
    for _ in range(num_variants):
        variants.append(perturb_text(original_query, strategy="random"))
    return variants
```

### Usage in validation harness
Inside the evaluation loop (e.g., `evaluate_operator`), for each test query, generate `N` paraphrase variants. For each variant, run the operator and check if the top‑10 results overlap with the original query’s top‑10 (or with ground truth). Report average recall@10 across variants as a “paraphrase robustness” metric.

```python
# Inside validation_harness.py evaluation function
for query_text, relevant_ids in test_queries:
    variants = generate_paraphrase_queries(query_text, num_variants=5)
    variant_recalls = []
    for v in variants:
        v_hash = text_to_hash(v)  # your hashing function
        scores = operator.score(v_hash, all_candidate_hashes)
        top10 = get_top_k_indices(scores, 10)
        recall = len(set(top10) & set(relevant_ids)) / len(relevant_ids)
        variant_recalls.append(recall)
    avg_recall = sum(variant_recalls) / len(variant_recalls)
    # accumulate for final report
```

This adds a lightweight robustness test without external dependencies, directly in the existing harness.

---

## Summary of integration steps

1. **Local Consensus operator**  
   - Create `src/cgt_score/local_consensus.rs` with the code above.  
   - Add `pub mod local_consensus;` to `src/cgt_score.rs`.  
   - Add `LocalConsensus { k: usize }` variant to `CgtScoreOperator` enum and delegate in the `score` method.  
   - In Python registry, add entry `"local_consensus"` with `k=100`, status `"shadow"`.

2. **Compile‑fix loop**  
   - Add `compile_fix_score_body` and helpers to `cgt_v2/auto_codegen.py`.  
   - Modify `phase6_codegen.generate_score_operator()` to call it after initial LLM generation.  
   - Ensure the daemon’s `generate` command uses the updated codegen pipeline.

3. **Paraphrase adversarial queries**  
   - Add `perturb_text` and `generate_paraphrase_queries` to `validation_harness.py`.  
   - Extend the evaluation loop to measure paraphrase robustness for each operator.

All changes are concrete, use only safe Rust (no extra crates), and keep auto‑promotion locked to `shadow` until manual validation passes.
