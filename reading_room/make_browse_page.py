"""READING ROOM Phase 2b — static browse page over the tuned basins.
Self-contained vanilla HTML+inline JS; no server, no frameworks.
Data: reading_room/basins_v2.jsonl + concept->paper map from the
crystal_mind import subset. Output: ~/Desktop/reading_room_basins.html
"""
import json, sqlite3, html

DB = "/Users/mac/Desktop/Phoenix All Folders/red-phoenix/crystal_mind.db"
BASINS = "/Users/mac/yellow_phoenix/reading_room/basins_v2.jsonl"
OUT = "/Users/mac/Desktop/reading_room_basins.html"

con = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
papers = con.execute(
    "SELECT id, title, concepts FROM papers WHERE concepts IS NOT NULL AND concepts != ''"
).fetchall()
con.close()

concept_papers = {}   # concept -> [(pid, title)]
for pid, title, clist in papers:
    for c in set(x.strip() for x in clist.split(",")):
        if c:
            concept_papers.setdefault(c, []).append((pid, (title or "untitled")[:110]))

basins = [json.loads(l) for l in open(BASINS)]
concept_to_basins = {}
for b in basins:
    for m in b["members"]:
        concept_to_basins.setdefault(m, []).append(b["basin"])

# paper -> its basins (via the paper's concepts that are basin members)
paper_basins = {}
for c, plist in concept_papers.items():
    if c in concept_to_basins:
        for pid, _ in plist:
            paper_basins.setdefault(pid, set()).update(concept_to_basins[c])

def esc(s): return html.escape(str(s), quote=True)

basin_blocks = []
for b in basins:
    members = b["members"]
    papers_html = []
    seen = set()
    for m in members[:6]:
        for pid, title in concept_papers.get(m, [])[:2]:
            if pid in seen: continue
            seen.add(pid)
            nb = sorted(paper_basins.get(pid, []))
            links = " · ".join(
                f'<a href="#basin{i}" onclick="showBasin({i})">basin {i}</a>' for i in nb[:4])
            papers_html.append(f'<li><i>{esc(title)}</i> — {links}</li>')
            if len(seen) >= 8: break
        if len(seen) >= 8: break
    mem = ", ".join(esc(m) for m in members[:24]) + (" …" if len(members) > 24 else "")
    basin_blocks.append(f'''
<details class="basin" id="basin{b['basin']}" data-key="{esc(' '.join(members).lower())}">
<summary><b>basin {b['basin']}</b> · size {b['size']} · <span class="mem">{mem}</span></summary>
<div class="body"><div class="col"><h4>member concepts ({len(members)})</h4><p>{mem}</p></div>
<div class="col"><h4>sample papers (with neighborhood links)</h4><ul>{''.join(papers_html) or '<li>none in labeled subset</li>'}</ul></div></div>
</details>''')

page = f'''<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Reading Room — concept basins</title>
<style>
body{{font-family:-apple-system,Segoe UI,Roboto,sans-serif;max-width:1100px;margin:24px auto;padding:0 16px;color:#1a1a2e}}
h1{{margin-bottom:2px}} .label{{background:#fff3cd;border:1px solid #e0c97f;padding:8px 12px;border-radius:6px;font-size:13px;margin:10px 0 18px}}
#q{{width:100%;padding:10px;font-size:15px;border:1px solid #bbb;border-radius:6px;margin-bottom:14px}}
details.basin{{border:1px solid #ddd;border-radius:6px;margin:6px 0;padding:2px 10px;background:#fafafa}}
details.basin[open]{{background:#fff}}
summary{{cursor:pointer;padding:8px 4px;font-size:14px}} .mem{{color:#555;font-size:12.5px}}
.body{{display:flex;gap:24px;padding:4px 8px 12px}} .col{{flex:1}} h4{{margin:6px 0;font-size:12.5px;color:#333;text-transform:uppercase;letter-spacing:.4px}}
ul{{margin:4px 0;padding-left:18px;font-size:13px}} p{{font-size:13px;color:#333}}
a{{color:#2a5db0;text-decoration:none}} a:hover{{text-decoration:underline}}
.count{{color:#777;font-size:13px}}
</style></head><body>
<h1>📚 Reading Room — concept basins</h1>
<div class="label"><b>Prototype — honest label:</b> {len(basins)} basins from <b>6,545 labeled papers of the 5.6M corpus</b>. Coverage growing (Phase 3). Basins are a discovery aid, not a retrieval path.</div>
<input id="q" placeholder="filter basins by keyword… (e.g. phenomenology, slurm, finance)" oninput="filter()">
<div class="count" id="cnt"></div>
{''.join(basin_blocks)}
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
print(f"WROTE {OUT} ({os.path.getsize(OUT)//1024} KB); basins {len(basins)}; "
      f"concepts mapped {len(concept_papers)}; papers cross-linked {len(paper_basins)}")
