# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""Convert the complete Yellow Phoenix guide text to a PDF on the Desktop."""
from pathlib import Path
from fpdf import FPDF

YP_ROOT = Path.home() / "yellow_phoenix"
TXT = YP_ROOT / "reports" / "complete_yellow_guide.txt"
PDF = Path.home() / "Desktop" / "complete_yellow_guide.pdf"

text = TXT.read_text(encoding="utf-8", errors="ignore")
# Sanitize to latin-1 for the default Helvetica font
text = text.encode("latin-1", "replace").decode("latin-1")

pdf = FPDF(orientation="P", unit="mm", format="Letter")
pdf.set_auto_page_break(auto=True, margin=15)
pdf.add_page()
pdf.set_font("Helvetica", size=10)

for raw_line in text.splitlines():
    line = raw_line.rstrip()
    pdf.write(5, line)
    pdf.ln(5)

PDF.parent.mkdir(parents=True, exist_ok=True)
pdf.output(str(PDF))
print(f"PDF saved: {PDF}")
print(f"Pages: {pdf.page_no()}")
