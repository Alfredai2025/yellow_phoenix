#!/usr/bin/env python3
import html
from pathlib import Path
from weasyprint import HTML

src = Path("/Users/mac/Desktop/YP_Complete_System_Audit.txt")
dst = Path("/Users/mac/Desktop/YP_Complete_System_Audit.pdf")

text = src.read_text(encoding="utf-8")
escaped = html.escape(text)

html_doc = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Yellow Phoenix Complete System Audit</title>
<style>
  @page {{ size: letter; margin: 0.6in; }}
  body {{ font-family: "Menlo", "Consolas", "DejaVu Sans Mono", monospace; font-size: 7.5pt; line-height: 1.25; color: #222; }}
  pre {{ white-space: pre-wrap; word-wrap: break-word; margin: 0; }}
  h1, h2, h3 {{ font-family: "Helvetica Neue", "Arial", sans-serif; }}
</style>
</head>
<body>
<pre>{escaped}</pre>
</body>
</html>
"""

HTML(string=html_doc).write_pdf(str(dst))
print(f"PDF written: {dst}")
print(f"Size: {dst.stat().st_size} bytes")
