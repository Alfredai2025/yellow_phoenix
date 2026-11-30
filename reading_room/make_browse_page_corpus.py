"""READING ROOM Phase 3 — re-point the browse page at FULL-CORPUS basins.
Same generator design as Phase 2b, fed from basins_corpus.jsonl +
corpus_concepts.jsonl + papers_arxiv_1m titles. Label updated: full corpus,
lexical-path caveat on the page.
"""
import json, sqlite3, html

CORPUS = "/Users/mac/yellow_phoenix/data/papers_arxiv_1m.db"
CONCEPTS = "/Users/mac/yellow_phoenix/reading_room/corpus_concepts.jsonl"
BASINS = "/Users/mac/yellow_phoenix/reading_room/basins_corpus.jsonl"
OUT = "/Users/mac/Desktop/reading_room_basins.html"

basins = [json.loads(l) for l in open(BASINS)]
concept_to_basins = {}
for b in basins:
    for m in b["members"]:
        concept_to_basins.setdefault(m, []).append(b["basin"])

# concept -> up to 6 (pid, title) via corpus_concepts (streamed, bounded RAM)
con = sqlite3.connect(f"file:{CORPUS}?mode=ro", uri=True)
titles = {}
concept_papers = {}
need = set(concept_to_basins)
with open(CONCEPTS) as f:
    for ln in f:
        r = json.loads(ln)
        hits = [c for c in r["concepts"] if c in need]
        if not hits: continue
        pid = r["pid"]
        t = titles.get(pid)
        if t is None:
            row = con.execute("SELECT title FROM papers WHERE id=?", (pid,)).fetchone()
            t = (row[0] if row and row[0] else "untitled")[:110]
            titles[pid] = t
        for c in hits:
            if len(concept_papers.setdefault(c, [])) < 6:
                concept_papers[c].append((pid, t))
con.close()

paper_basins = {}
for c, plist in concept_papers.items():
    for pid, _ in plist:
        paper_basins.setdefault(pid, set()).update(concept_to_basins[c])

def esc(s): return html.escape(str(s), quote=True)
blocks = []
for b in basins:
    members = b["members"]
    papers_html, seen = [], set()
    for m in members[:6]:
        for pid, title in concept_papers.get(m, [])[:2]:
            if pid in seen: continue
            seen.add(pid)
            nb = sorted(paper_basins.get(pid, []))
            links = " · ".join(f'<a href="#basin{i}" onclick="showBasin({i})">basin {i}</a>' for i in nb[:4])
            papers_html.append(f'<li><i>{esc(title)}</i> — {links}</li>')
            if len(seen) >= 8: break
        if len(seen) >= 8: break
    mem = ", ".join(esc(m) for m in members[:24]) + (" …" if len(members) > 24 else "")
    blocks.append(f'''
<details class="basin" id="basin{b['basin']}" data-key="{esc(' '.join(members).lower())}">
<summary><b>basin {b['basin']}</b> · size {b['size']} · <span class="mem">{mem}</span></summary>
<div class="body"><div class="col"><h4>member concepts ({len(members)})</h4><p>{mem}</p></div>
<div class="col"><h4>sample papers (with neighborhood links)</h4><ul>{''.join(papers_html) or '<li>none matched</li>'}</ul></div></div>
</details>''')

page = f'''<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Reading Room — concept basins (full corpus)</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a2e}}
h1{{margin-bottom:2px}} .label{{background:#e7f3e7;border:1px solid #a9d1a9;padding:8px 12px;border-radius:6px;font-size:13px;margin:10px 0 18px}}
#q{{width:100%;padding:10px;font-size:15px;border:1px solid #bbb;border-radius:6px;margin-bottom:14px}}
details.basin{{border:1px solid #ddd;border-radius:6px;margin:6px 0;padding:2px 10px;background:#fafafa}}
details.basin[open]{{background:#fff}}
summary{{cursor:pointer;padding:8px 4px;font-size:14px}} .mem{{color:#555;font-size:12.5px}}
.body{{display:flex;gap:24px;padding:4px 8px 12px}} .col{{flex:1}} h4{{margin:6px 0;font-size:12.5px;color:#333;text-transform:uppercase;letter-spacing:.4px}}
ul{{margin:4px 0;padding-left:18px;font-size:13px}} p{{font-size:13px;color:#333}}
a{{color:#2a5db0;text-decoration:none}} a:hover{{text-decoration:underline}}
.count{{color:#777;font-size:13px}}
</style></head><body>
<h1>📚 Reading Room — concept basins (full corpus)</h1>
<div class="label"><b>Full corpus</b>: {len(basins)} basins from <b>1,266,270 arXiv papers</b> (lexical concept extraction against a 152k banked vocabulary; DF-knee stopword filter; jaccard floor 0.20). Basins are a <b>discovery aid, not a retrieval path</b>. Known limitation: language-general vocab basins (FR/ID/PT/ES) and broad lexical matching — Phase 4 polish (language tags, embedding concepts).</div>
<input id="q" placeholder="filter basins by keyword… (e.g. gans, auv, bandit, nsga)" oninput="filter()">
<div class="count" id="cnt"></div>
{''.join(blocks)}
<script>
function filter() {{
  const q = document.getElementById('q').value.toLowerCase(); let n = 0;
  document.querySelectorAll('details.basin').forEach(d => {{
    const hit = !q || d.dataset.key.includes(q) || d.textContent.toLowerCase().includes(q);
    d.style.display = hit ? '' : 'none'; if (hit) n++;
  }});
  document.getElementById('cnt').textContent = n + ' basins shown';
}}
function showBasin(i) {{
  const d = document.getElementById('basin' + i);
  if (d) {{ d.open = true; d.scrollIntoView({{behavior:'smooth', block:'center'}}); }}
}}
filter();
</script>
</body></html>'''
open(OUT, "w").write(page)
import os
print(f"WROTE {OUT} ({os.path.getsize(OUT)//1024} KB); basins {len(basins)}; concepts mapped {len(concept_papers)}")
