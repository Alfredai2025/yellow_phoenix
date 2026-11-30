#!/usr/bin/env python3
"""Convert docs/WIRING_DIAGNOSIS.md into a styled PDF on the Desktop."""
import pathlib
import markdown
from weasyprint import HTML, CSS

MD_PATH = pathlib.Path(__file__).parent / "docs" / "WIRING_DIAGNOSIS.md"
OUT_PATH = pathlib.Path.home() / "Desktop" / "Yellow_Phoenix_Wiring_Diagnosis.pdf"

md_text = MD_PATH.read_text(encoding="utf-8")

# Convert markdown to HTML body
body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code"],
)

# Build full HTML with styling
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Yellow Phoenix Wiring Diagnosis</title>
<style>
@page {{
  size: A4;
  margin: 2cm 1.8cm;
  @bottom-center {{
    content: counter(page);
    font-size: 9pt;
    color: #888;
  }}
}}
* {{ box-sizing: border-box; }}
body {{
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, "Apple Color Emoji", sans-serif;
  font-size: 10.5pt;
  line-height: 1.55;
  color: #222;
}}
h1, h2, h3 {{
  color: #1a1a1a;
  font-weight: 700;
  margin-top: 1.4em;
  margin-bottom: 0.5em;
}}
h1 {{ font-size: 22pt; border-bottom: 2px solid #f4b400; padding-bottom: 0.3em; }}
h2 {{ font-size: 15pt; color: #b45f06; border-bottom: 1px solid #ddd; padding-bottom: 0.2em; }}
h3 {{ font-size: 12pt; color: #444; }}
p {{ margin: 0.6em 0; }}
ul, ol {{ margin: 0.6em 0; padding-left: 1.4em; }}
li {{ margin: 0.25em 0; }}
code {{
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
  background: #f5f5f5;
  padding: 0.15em 0.35em;
  border-radius: 4px;
  font-size: 9.5pt;
}}
pre {{
  background: #f8f8f8;
  border: 1px solid #e0e0e0;
  border-radius: 6px;
  padding: 0.8em;
  overflow-x: auto;
  font-size: 9pt;
  line-height: 1.4;
}}
table {{
  width: 100%;
  border-collapse: collapse;
  margin: 0.8em 0;
  font-size: 9.8pt;
}}
th, td {{
  border: 1px solid #ddd;
  padding: 0.45em 0.6em;
  text-align: left;
  vertical-align: top;
}}
th {{
  background: #f0f0f0;
  font-weight: 600;
}}
tr:nth-child(even) {{ background: #fafafa; }}
.cover {{
  page-break-after: always;
  text-align: center;
  padding-top: 6cm;
}}
.cover h1 {{
  font-size: 32pt;
  border: none;
  color: #b45f06;
  margin-bottom: 0.2em;
}}
.cover .subtitle {{
  font-size: 14pt;
  color: #555;
  margin-bottom: 2em;
}}
.cover .meta {{
  font-size: 11pt;
  color: #666;
  line-height: 1.8;
}}
.badge {{
  display: inline-block;
  padding: 0.2em 0.6em;
  border-radius: 12px;
  font-size: 8.5pt;
  font-weight: 600;
  color: #fff;
  margin-right: 0.3em;
}}
.badge-green {{ background: #2e7d32; }}
.badge-yellow {{ background: #f9a825; color: #222; }}
.badge-red {{ background: #c62828; }}
.flow {{
  background: #fff8e1;
  border-left: 4px solid #f4b400;
  padding: 0.8em 1em;
  margin: 0.8em 0;
  border-radius: 0 6px 6px 0;
  font-family: "SFMono-Regular", Menlo, Monaco, Consolas, monospace;
  font-size: 9.5pt;
  line-height: 1.6;
}}
.toc {{
  page-break-after: always;
}}
.toc h2 {{ color: #1a1a1a; }}
.toc ul {{ list-style: none; padding-left: 0; }}
.toc li {{ margin: 0.4em 0; }}
</style>
</head>
<body>
  <div class="cover">
    <h1>Yellow Phoenix</h1>
    <div class="subtitle">Wiring Diagnosis &amp; Cleanup Plan</div>
    <div class="meta">
      Branch: <code>phoenix-bench-windows-v2</code><br>
      Audit date: 2026-07-23<br>
      Build: <span class="badge badge-green">cargo check ✅</span><br>
      Tests: <span class="badge badge-green">204 passed ✅</span>
    </div>
  </div>
  {body}
</body>
</html>
"""

HTML(string=html).write_pdf(str(OUT_PATH))
print(f"PDF written to: {OUT_PATH}")
print(f"Size: {OUT_PATH.stat().st_size / 1024:.1f} KB")
