#!/usr/bin/env python3
"""
Thermal-safe 3M embedding for Yellow Phoenix.
- Batch 256
- Time-based cooldown: pause 20s every 2 min (no temp sensor needed)
- Checkpoint every 5,000 papers
"""
import os, time, sqlite3, numpy as np, torch
from sentence_transformers import SentenceTransformer

DB_PATH       = "data/phoenix_arxiv_1m.db"
EMB_PATH      = "data/embeddings_3m.npy"
CHECK_PATH    = "data/embed_checkpoint.txt"
BATCH         = 256
DIM           = 384
DEVICE        = "mps" if torch.backends.mps.is_available() else "cpu"
CHECK_EVERY   = 5000
COOLDOWN_EVERY = 120   # seconds
COOLDOWN_FOR  = 20     # seconds

print("=" * 60)
print("YELLOW PHOENIX — Thermal-Safe 3M Embed")
print(f"Device: {DEVICE}  |  Batch: {BATCH}")
print(f"Cooldown: {COOLDOWN_FOR}s pause every {COOLDOWN_EVERY}s")
print("=" * 60)
print("WARNING: Keep Mac on a hard surface. Do NOT close lid.")
print("=" * 60 + "\n")

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()
c.execute("SELECT COUNT(*) FROM papers")
total = c.fetchone()[0]
print(f"Total papers: {total:,}")

# Memmap
if not os.path.exists(EMB_PATH):
    dummy = np.memmap(EMB_PATH, dtype=np.float32, mode='w+', shape=(total, DIM))
    dummy.flush()
    del dummy
embeddings = np.memmap(EMB_PATH, dtype=np.float32, mode='r+', shape=(total, DIM))

# Resume
start_idx = 0
if os.path.exists(CHECK_PATH):
    with open(CHECK_PATH) as f:
        start_idx = int(f.read().strip())
    print(f"Resuming from paper {start_idx:,}")

model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)

# Stream
c.execute("SELECT rowid, title, abstract FROM papers ORDER BY rowid")
batch_texts, batch_indices = [], []
processed = start_idx
last_check = start_idx
cycle_start = time.time()
last_cooldown = time.time()

for rowid, title, abstract in c:
    if rowid <= start_idx:
        continue

    text = f"{title or ''}. {abstract or ''}"[:512]
    batch_texts.append(text)
    batch_indices.append(rowid - 1)

    if len(batch_texts) >= BATCH:
        vecs = model.encode(batch_texts, batch_size=BATCH, convert_to_numpy=True, show_progress_bar=False)
        for i, idx in enumerate(batch_indices):
            embeddings[idx] = vecs[i]
        embeddings.flush()

        processed += len(batch_texts)
        batch_texts, batch_indices = [], []

        # Progress report
        if processed - last_check >= CHECK_EVERY:
            elapsed = time.time() - cycle_start
            rate = (processed - last_check) / elapsed
            pct = processed / total * 100
            print(f"  [{processed:,} / {total:,}] {pct:.1f}%  |  {rate:.0f} papers/sec  |  est remaining: {(total-processed)/rate/3600:.1f}h")
            with open(CHECK_PATH, 'w') as f:
                f.write(str(processed))
            last_check = processed
            cycle_start = time.time()

        # Time-based cooldown
        if time.time() - last_cooldown >= COOLDOWN_EVERY:
            print(f"\n[COOLDOWN] Running for {COOLDOWN_EVERY}s — pausing {COOLDOWN_FOR}s to cool...")
            time.sleep(COOLDOWN_FOR)
            last_cooldown = time.time()
            cycle_start = time.time()  # reset rate timer
            print("  [COOLDOWN] Resuming...\n")

# Final batch
if batch_texts:
    vecs = model.encode(batch_texts, batch_size=BATCH, convert_to_numpy=True, show_progress_bar=False)
    for i, idx in enumerate(batch_indices):
        embeddings[idx] = vecs[i]
    embeddings.flush()
    processed += len(batch_texts)

with open(CHECK_PATH, 'w') as f:
    f.write(str(total))

conn.close()
print(f"\nDONE — {processed:,} papers embedded.")
print(f"File: {EMB_PATH}  ({os.path.getsize(EMB_PATH)/1e9:.2f} GB)")
