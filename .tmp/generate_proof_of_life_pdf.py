#!/usr/bin/env python3
"""Generate a PDF of all Yellow Phoenix proof-of-life records and save to Desktop."""

import markdown
from pathlib import Path
from weasyprint import HTML, CSS

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DESKTOP = Path.home() / "Desktop"
OUTPUT_PDF = DESKTOP / "Yellow_Phoenix_Proof_of_Life.pdf"

md_path = PROJECT_ROOT / "PROOF_OF_LIFE.md"
chain_path = PROJECT_ROOT / "logs" / "proof" / "proof_of_life_chain.txt"

parts = []

# Part 1: PROOF_OF_LIFE.md
parts.append("# Yellow Phoenix — Proof of Life\n")
parts.append("## Part I: PROOF_OF_LIFE.md (narrative entries)\n")
if md_path.exists():
    parts.append(md_path.read_text(encoding="utf-8"))
else:
    parts.append("_PROOF_OF_LIFE.md not found._\n")

# Part 2: cryptographic + narrative chain
parts.append("\n---\n\n")
parts.append("## Part II: logs/proof/proof_of_life_chain.txt\n")
parts.append(
    "_Contains legacy narrative entries plus the cryptographic chain (entries link via `prev_hash` → `SIGNATURE`)._\n\n"
)
if chain_path.exists():
    chain_text = chain_path.read_text(encoding="utf-8")
    parts.append("```text\n")
    parts.append(chain_text)
    if not chain_text.endswith("\n"):
        parts.append("\n")
    parts.append("```\n")
else:
    parts.append("_proof_of_life_chain.txt not found._\n")

md_text = "".join(parts)

html_body = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code", "toc"],
)

html = f"""<!DOCTYPE html>
<html>
<head>
<meta charset="utf-8">
<title>Proof of Life — Yellow Phoenix</title>
</head>
<body>
{html_body}
</body>
</html>
"""

css = CSS(string="""
@page {
    size: letter;
    margin: 1in;
    @bottom-center {
        content: "Page " counter(page) " of " counter(pages);
        font-size: 9pt;
        color: #666;
    }
}
body {
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 10.5pt;
    line-height: 1.55;
    color: #222;
}
h1 {
    font-size: 24pt;
    color: #1a1a1a;
    border-bottom: 2px solid #333;
    padding-bottom: 0.2em;
    margin-top: 0;
}
h2 {
    font-size: 16pt;
    color: #2a2a2a;
    margin-top: 1.5em;
    border-bottom: 1px solid #ccc;
    padding-bottom: 0.15em;
}
h3 {
    font-size: 13pt;
    color: #333;
    margin-top: 1.2em;
}
p {
    margin: 0.8em 0;
}
code {
    font-family: "Menlo", "Consolas", monospace;
    font-size: 9pt;
    background: #f4f4f4;
    padding: 0.1em 0.3em;
    border-radius: 3px;
}
pre {
    background: #f8f8f8;
    border: 1px solid #ddd;
    border-radius: 4px;
    padding: 0.7em;
    overflow-x: auto;
    font-size: 8pt;
    line-height: 1.35;
    white-space: pre-wrap;
    word-wrap: break-word;
}
pre code {
    background: transparent;
    padding: 0;
}
table {
    width: 100%;
    border-collapse: collapse;
    margin: 1em 0;
    font-size: 10pt;
}
th, td {
    border: 1px solid #bbb;
    padding: 6px 8px;
    text-align: left;
}
th {
    background: #eee;
    font-weight: bold;
}
ul, ol {
    margin: 0.8em 0;
    padding-left: 1.5em;
}
li {
    margin: 0.3em 0;
}
strong {
    color: #000;
}
hr {
    border: none;
    border-top: 1px solid #ccc;
    margin: 1.5em 0;
}
""")

HTML(string=html).write_pdf(str(OUTPUT_PDF), stylesheets=[css])
print(f"PDF saved to: {OUTPUT_PDF}")
