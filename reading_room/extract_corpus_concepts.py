"""READING ROOM Phase 3 — corpus-scale concept extraction (scrappy lexical path).
Streaming, resumable; checkpoint every 100k. Two modes:
  --limit N   benchmark / partial run
  (default)   full run, resuming from checkpoint
Vocabulary: the 152,127 distinct concept_names banked in domain_concepts.
Extraction: single-word concepts via token-set intersection; multi-word via
one compiled word-boundary alternation. Output: reading_room/corpus_concepts.jsonl
(one row per paper: {"pid", "concepts": [...]}), checkpoint: corpus_ckpt.txt.
"""
import json, re, sqlite3, sys, time
from collections import Counter

DB = "/Users/mac/yellow_phoenix/data/papers_arxiv_1m.db"
VOCAB_DB = "/Users/mac/Desktop/Phoenix All Folders/red-phoenix/crystal_mind.db"
OUT = "/Users/mac/yellow_phoenix/reading_room/corpus_concepts.jsonl"
CKPT = "/Users/mac/yellow_phoenix/reading_room/corpus_ckpt.txt"
T0 = time.time()

t = sqlite3.connect(f"file:{VOCAB_DB}?mode=ro", uri=True)
vocab = [r[0] for r in t.execute("SELECT DISTINCT concept_name FROM domain_concepts")]
t.close()
# SPEED-PASS v2 (2026-10-28): v1's 38k-alternation regex = 22ms/paper (7.8h projected)
# -> killed at the 100k benchmark per ruling. v2: normalize every vocab entry to a
# token TUPLE; match 1-grams by set, 2-4-grams by sliding-window tuple lookup.
# All O(tokens/paper), no per-paper regex beyond one tokenize.
tok_re = re.compile(r"[a-z0-9]+")
norm = lambda v: tuple(tok_re.findall(v.lower()))
vocab_t = {norm(v) for v in vocab if norm(v)}
uni = {t[0] for t in vocab_t if len(t) == 1}
ngr = {t for t in vocab_t if len(t) >= 2}
maxn = max(len(t) for t in ngr)
print(f"vocab tuples {len(vocab_t)}: 1-gram {len(uni)}, n-gram {len(ngr)} (max width {maxn}) "
      f"({time.time()-T0:.0f}s)", flush=True)

start_pid = ""
try:
    with open(CKPT) as f: start_pid = f.read().strip()
except FileNotFoundError: pass

limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
cur = con.cursor()
done = 0
if start_pid:
    done = cur.execute("SELECT COUNT(*) FROM papers WHERE id <= ?", (start_pid,)).fetchone()[0]
print(f"resume: pid > {start_pid!r} (~{done} done); limit {limit}", flush=True)

n_hits = 0
mode = "a" if start_pid else "w"
last = None
with open(OUT, mode) as out:
    while True:
        q = ("SELECT id, title, abstract FROM papers WHERE id > ? ORDER BY id LIMIT 50000"
             if start_pid else
             "SELECT id, title, abstract FROM papers ORDER BY id LIMIT 50000")
        rows = cur.execute(q, (start_pid,)).fetchall() if start_pid else cur.execute(q).fetchall()
        if not rows: break
        for pid, title, abstract in rows:
            toks = tok_re.findall(((title or "") + " " + (abstract or "")).lower())
            hits = {w for w in toks if w in uni}
            n = len(toks)
            for i in range(n):
                for w in range(2, maxn + 1):
                    if i + w <= n:
                        tp = tuple(toks[i:i + w])
                        if tp in ngr:
                            hits.add(" ".join(tp))
            if hits: n_hits += 1
            out.write(json.dumps({"pid": pid, "concepts": sorted(hits)}) + "\n")
            last = pid
        start_pid = last
        done += len(rows)
        with open(CKPT, "w") as f: f.write(str(start_pid))
        print(f"  {done} papers, {n_hits} with >=1 concept ({100*n_hits/max(done,1):.1f}%), "
              f"{(time.time()-T0)/done*1e6:.0f}us/paper ({time.time()-T0:.0f}s)", flush=True)
        if limit and done >= limit: break
con.close()
print(f"DONE phase3-extract: {done} papers, {n_hits} labeled ({100*n_hits/max(done,1):.1f}%) in {time.time()-T0:.0f}s")
