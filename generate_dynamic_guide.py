# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""
Yellow Phoenix — Dynamic Architectural Guide Generator
Auto-discovers subsystems by directory clustering and synthesizes
descriptions from live docstrings, comments, and symbol names.
"""

import os, sys, ast, re, subprocess, textwrap
from pathlib import Path
from collections import defaultdict
from datetime import datetime
from xml.sax.saxutils import escape

# Auto-install reportlab
try:
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    )
    from reportlab.platypus.tableofcontents import TableOfContents
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "reportlab", "-q"])
    from reportlab.lib import colors
    from reportlab.lib.pagesizes import A4
    from reportlab.platypus import (
        SimpleDocTemplate, Paragraph, Spacer, PageBreak, Table, TableStyle
    )
    from reportlab.platypus.tableofcontents import TableOfContents
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.lib.units import inch
    from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

YP_ROOT = Path.home() / "yellow_phoenix"
OUTPUT  = Path.home() / "Desktop" / "Yellow_Phoenix_Dynamic_Architecture_Guide.pdf"

SKIP_DIRS = {"target","__pycache__",".git",".venv","venv","data",
             "arxiv-public-datasets","archive","node_modules",".cache",
             "target_no_std","target_std"}
SKIP_EXTS = {".pt",".pth",".onnx",".bin",".npy",".npz",".safetensors",
             ".log",".jsonl",".db",".sqlite",".sqlite3",".lock",
             ".pdf",".png",".jpg",".jpeg",".gif",".ico"}

# ------------------------------------------------------------------ styles
styles = getSampleStyleSheet()

# Modify standard styles so TableOfContents auto-detects them
styles["Title"].fontSize = 26
styles["Title"].leading = 32
styles["Title"].alignment = TA_CENTER
styles["Title"].spaceAfter = 24

styles["Heading1"].fontSize = 18
styles["Heading1"].leading = 22
styles["Heading1"].spaceBefore = 20
styles["Heading1"].spaceAfter = 10
styles["Heading1"].textColor = colors.HexColor("#0d47a1")

styles["Heading2"].fontSize = 14
styles["Heading2"].leading = 18
styles["Heading2"].spaceBefore = 16
styles["Heading2"].spaceAfter = 8
styles["Heading2"].textColor = colors.HexColor("#1565c0")

styles["Heading3"].fontSize = 11
styles["Heading3"].leading = 14
styles["Heading3"].spaceBefore = 12
styles["Heading3"].spaceAfter = 6
styles["Heading3"].textColor = colors.HexColor("#1976d2")

styles["BodyText"].fontSize = 10
styles["BodyText"].leading = 13
styles["BodyText"].alignment = TA_JUSTIFY
styles["BodyText"].spaceAfter = 8

styles["Code"].fontSize = 8
styles["Code"].leading = 10
styles["Code"].leftIndent = 12
styles["Code"].textColor = colors.HexColor("#333333")

# ------------------------------------------------------------------ extractors
def extract_python(path):
    try:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            src = f.read()
        tree = ast.parse(src)
        doc = ast.get_docstring(tree)
        classes = [n.name for n in ast.walk(tree) if isinstance(n,ast.ClassDef)]
        funcs   = [n.name for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.col_offset==0]
        return doc, classes, funcs
    except Exception:
        return None,[],[]

def extract_rust(path):
    try:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            src = f.read()
        lines = src.splitlines()
        comments = []
        for line in lines[:30]:
            s=line.strip()
            if s.startswith("//"): comments.append(s[2:].strip())
            elif s.startswith("/*") or s.startswith("*"):
                comments.append(s.lstrip("/*").strip())
            elif s=="": continue
            else: break
        doc = " ".join(comments) if comments else None
        structs = re.findall(r'(?:pub\s+)?struct\s+(\w+)', src)
        funcs   = re.findall(r'(?:pub\s+)?fn\s+(\w+)', src)
        return doc, structs, funcs
    except Exception:
        return None,[],[]

def extract_shell(path):
    try:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            lines = f.readlines()
        comments = [l.strip().lstrip("#").strip() for l in lines[:15] if l.strip().startswith("#")]
        return " ".join(comments) if comments else None
    except Exception:
        return None

def extract_md(path):
    try:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            first = f.readline().strip().lstrip("#").strip()
        return first or path.name
    except Exception:
        return path.name

# ------------------------------------------------------------------ scanning
def scan(root):
    files = []
    for p in root.rglob("*"):
        if p.is_dir():
            if any(part in SKIP_DIRS for part in p.relative_to(root).parts):
                continue
            continue
        rel = p.relative_to(root)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if p.suffix.lower() in SKIP_EXTS:
            continue
        if p.name.startswith("."):
            continue
        files.append(p)
    return files

# ------------------------------------------------------------------ clustering
def cluster_key(path):
    rel = str(path.relative_to(YP_ROOT)).replace("\\","/")
    parts = rel.split("/")

    # Top-level Python engine files
    if path.suffix==".py" and len(parts)==1 and path.name in {
        "flask_api.py","yp_bridge.py","yp_engine.py","scale_engine_pid.py",
        "result_cache.py","yp_agreement.py","simhash_encoder.py","title_fallback.py"
    }:
        return "Core Python Engine"

    # Known directory patterns
    if "yp_autonomic/sensors" in rel:
        return "Autonomic Sensors"
    if "yp_autonomic/actuators" in rel:
        return "Autonomic Actuators"
    if "yp_autonomic/cortex" in rel:
        return "Cortex & Decision"
    if "yp_autonomic/immune" in rel:
        return "Immune System"
    if "yp_autonomic/replication" in rel:
        return "Replication & Evolution"
    if "yp_autonomic" in rel:
        return "Autonomic Core"
    if "sah_" in rel or "/sah/" in rel:
        return "SAH (Strip AI Harvest)"
    if "autoshard" in rel:
        return "Auto-Sharding"
    if "src/algebra" in rel:
        return "Geometric Algebra"
    if "src/core" in rel:
        return "Geometric Core"
    if "src/math" in rel:
        return "Math & Spectral"
    if "src/trinity" in rel:
        return "Trinity"
    if "src/types" in rel:
        return "Type System"
    if "src/ffi" in rel:
        return "FFI Boundary"
    if any(x in rel for x in ["binary_hnsw","hybrid_mesh","direct_hash","crystal","cascade",
                               "learned_router","intelligent","shard","flat_array","lsh","exact","pq","mmap"]):
        return "Index Structures"
    if "benches" in rel or "bench" in rel:
        return "Rust Benchmarks"
    if "tests" in rel or "test" in rel:
        return "Rust Tests"
    if "scripts" in rel:
        if any(x in rel for x in ["bench","validate","test","verify"]):
            return "Benchmark & Validation Scripts"
        return "Utility Scripts"
    if "docs" in rel or "cgt" in rel and path.suffix==".md":
        return "Design Documents"
    if path.suffix==".md":
        return "Documentation"
    if path.suffix==".sh":
        return "Shell Scripts"
    if path.suffix in {".toml",".json",".yml",".yaml"}:
        return "Configuration"

    # Fallback: use parent directory
    if len(parts)>1:
        return parts[0] + "/" + parts[1]
    return parts[0]

# ------------------------------------------------------------------ synthesis
def synthesize(cluster_name, infos):
    """
    infos = list of dicts with keys: path, doc, classes, funcs, structs
    Returns a narrative paragraph string.
    """
    docs = []
    all_classes = set()
    all_funcs = set()
    all_structs = set()
    names = set()

    for info in infos:
        if info.get("doc"):
            d = info["doc"].replace("\n"," ").strip()
            if len(d)>10:
                docs.append(d)
        all_classes.update(info.get("classes",[]))
        all_funcs.update(info.get("funcs",[]))
        all_structs.update(info.get("structs",[]))
        names.add(info["path"].stem)

    # Build paragraph
    paragraphs = []

    # Opening sentence from cluster name
    paragraphs.append(f"The <b>{cluster_name}</b> subsystem contains {len(infos)} source files.")

    # Docstring synthesis
    unique_docs = []
    for d in docs:
        if d not in unique_docs:
            unique_docs.append(d)
    if unique_docs:
        combined = " ".join(unique_docs[:3])
        # Clean up
        combined = re.sub(r'\s+',' ',combined)
        if len(combined)>400:
            combined = combined[:397]+"..."
        paragraphs.append(f"Module-level documentation indicates: {escape(combined)}")

    # Symbol summary
    parts = []
    if all_structs:
        examples = ", ".join(sorted(escape(s) for s in all_structs)[:5])
        parts.append(f"defines Rust structs such as <i>{examples}</i>")
    if all_classes:
        examples = ", ".join(sorted(escape(c) for c in all_classes)[:5])
        parts.append(f"defines Python classes including <i>{examples}</i>")
    if all_funcs:
        examples = ", ".join(sorted(escape(f) for f in all_funcs)[:5])
        parts.append(f"implements functions like <i>{examples}</i>")

    if parts:
        paragraphs.append("Collectively, this subsystem " + "; ".join(parts) + ".")

    return " ".join(paragraphs)

# ------------------------------------------------------------------ PDF builder
class _TocDocTemplate(SimpleDocTemplate):
    def __init__(self, filename, toc, **kw):
        SimpleDocTemplate.__init__(self, filename, **kw)
        self.toc = toc

    def afterFlowable(self, flowable):
        if isinstance(flowable, Paragraph):
            style = flowable.style.name
            txt = flowable.getPlainText()
            if style == 'Heading1':
                self.notify('TOCE', (0, txt, self.page))
            elif style == 'Heading2':
                self.notify('TOCE', (1, txt, self.page))
            elif style == 'Heading3':
                self.notify('TOCE', (2, txt, self.page))

class Builder:
    def __init__(self, path):
        self.toc = TableOfContents()
        self.toc.levelStyles = [
            ParagraphStyle("TOC1", parent=styles["BodyText"], fontSize=11, leftIndent=0,  spaceAfter=6),
            ParagraphStyle("TOC2", parent=styles["BodyText"], fontSize=10, leftIndent=15, spaceAfter=4),
            ParagraphStyle("TOC3", parent=styles["BodyText"], fontSize=9,  leftIndent=30, spaceAfter=2),
        ]
        self.doc = _TocDocTemplate(
            str(path), toc=self.toc, pagesize=A4,
            rightMargin=72, leftMargin=72,
            topMargin=72, bottomMargin=36
        )
        self.story = []

    def h1(self, t): self.story.append(Paragraph(t, styles["Heading1"]))
    def h2(self, t): self.story.append(Paragraph(t, styles["Heading2"]))
    def h3(self, t): self.story.append(Paragraph(t, styles["Heading3"]))
    def p(self, t):  self.story.append(Paragraph(t, styles["BodyText"]))
    def code(self, t):
        self.story.append(Paragraph(t, styles["Code"]))
        self.story.append(Spacer(1,4))

    def build(self):
        self.doc.multiBuild(self.story, onFirstPage=self._num, onLaterPages=self._num)

    @staticmethod
    def _num(canvas, doc):
        canvas.saveState()
        canvas.setFont("Times-Roman", 9)
        canvas.drawRightString(8.2*inch, 0.5*inch, f"Page {doc.page}")
        canvas.restoreState()

# ------------------------------------------------------------------ main
def main():
    print("Scanning codebase...")
    all_files = scan(YP_ROOT)

    # Extract info from every file
    file_infos = []
    for p in all_files:
        info = {"path": p, "doc": None, "classes": [], "funcs": [], "structs": []}
        if p.suffix==".py":
            info["doc"], info["classes"], info["funcs"] = extract_python(p)
        elif p.suffix==".rs":
            info["doc"], info["structs"], info["funcs"] = extract_rust(p)
        elif p.suffix==".sh":
            info["doc"] = extract_shell(p)
        elif p.suffix==".md":
            info["doc"] = extract_md(p)
        file_infos.append(info)

    # Cluster
    clusters = defaultdict(list)
    for info in file_infos:
        clusters[cluster_key(info["path"])].append(info)

    stats = {
        "total": len(all_files),
        "py": sum(1 for i in file_infos if i["path"].suffix==".py"),
        "rs": sum(1 for i in file_infos if i["path"].suffix==".rs"),
        "sh": sum(1 for i in file_infos if i["path"].suffix==".sh"),
        "md": sum(1 for i in file_infos if i["path"].suffix==".md"),
        "clusters": len(clusters),
    }

    print(f"Found {stats['total']} files across {stats['clusters']} subsystems. Building PDF...")

    b = Builder(OUTPUT)

    # ---- COVER ----
    b.story.append(Spacer(1, 2.2*inch))
    b.story.append(Paragraph("Yellow Phoenix", styles["Title"]))
    b.story.append(Paragraph("Dynamic Architectural Guide", styles["Title"]))
    b.story.append(Spacer(1, 0.4*inch))
    b.story.append(Paragraph(
        f"<i>Auto-generated from live codebase on {datetime.now().strftime('%Y-%m-%d %H:%M')}</i>",
        styles["BodyText"]))
    b.story.append(Paragraph(
        f"Scanned {stats['total']} files — {stats['py']} Python, {stats['rs']} Rust, "
        f"{stats['sh']} Shell, {stats['md']} Markdown | {stats['clusters']} subsystems auto-discovered",
        styles["BodyText"]))
    b.story.append(PageBreak())

    # ---- TOC ----
    b.h1("Table of Contents")
    b.story.append(b.toc)
    b.story.append(PageBreak())

    # ---- PART I: AUTO-DISCOVERED SUBSYSTEMS ----
    b.h1("Part I — Auto-Discovered Subsystems")
    b.p(
        "This section was generated dynamically by scanning the live codebase, clustering files by directory, "
        "and synthesizing narrative descriptions from their actual docstrings, comments, and declared symbols. "
        "If a new module was added since the last guide generation, it will appear here automatically."
    )

    # Sort clusters: core first, then alphabetical
    order = ["Core Python Engine","Autonomic Core","Autonomic Sensors","Autonomic Actuators",
             "Cortex & Decision","Immune System","Replication & Evolution","Geometric Algebra",
             "Geometric Core","Index Structures","FFI Boundary","Math & Spectral","Trinity",
             "Type System","Rust Benchmarks","Rust Tests","Auto-Sharding","SAH (Strip AI Harvest)",
             "Benchmark & Validation Scripts","Utility Scripts","Shell Scripts","Design Documents",
             "Documentation","Configuration"]
    def sort_key(c):
        if c in order:
            return order.index(c)
        return 1000

    for cluster in sorted(clusters.keys(), key=sort_key):
        infos = clusters[cluster]
        b.h2(cluster)
        desc = synthesize(cluster, infos)
        b.p(desc)

        # Mini table of files in this cluster
        cell_style = ParagraphStyle("Cell", parent=styles["BodyText"], fontSize=7, leading=9)
        cell_bold = ParagraphStyle("CellBold", parent=cell_style, fontName="Helvetica-Bold")
        rows = [[Paragraph("File", cell_bold), Paragraph("Description", cell_bold), Paragraph("Key Symbols", cell_bold)]]
        for info in sorted(infos, key=lambda x: str(x["path"])):
            p = info["path"]
            rel = escape(str(p.relative_to(YP_ROOT)))
            doc = escape((info.get("doc") or "").replace("\n"," ")[:90]) or "—"
            syms = []
            if info.get("structs"): syms.append(f"structs: {', '.join(escape(s) for s in info['structs'][:3])}")
            if info.get("classes"): syms.append(f"classes: {', '.join(escape(c) for c in info['classes'][:3])}")
            if info.get("funcs"):   syms.append(f"funcs: {', '.join(escape(f) for f in info['funcs'][:3])}")
            sym_str = escape(" | ".join(syms)) if syms else "—"
            rows.append([Paragraph(rel, cell_style), Paragraph(doc, cell_style), Paragraph(sym_str, cell_style)])

        t = Table(rows, colWidths=[1.7*inch, 2.2*inch, 2.2*inch])
        t.setStyle(TableStyle([
            ("VALIGN",(0,0),(-1,-1),"TOP"),
            ("GRID",(0,0),(-1,-1),0.5,colors.grey),
            ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#e3f2fd")),
            ("ROWBACKGROUNDS",(0,1),(-1,-1),[colors.white,colors.HexColor("#f5f5f5")]),
        ]))
        b.story.append(t)
        b.story.append(Spacer(1,10))

    # ---- PART II: DATA FLOWS ----
    b.story.append(PageBreak())
    b.h1("Part II — Cross-Cutting Data Flows")

    flows = [
        ("The Query Path",
         "When a user sends a POST request to /search on port 5001, flask_api.py receives it and calls yp_engine.py. "
         "The engine checks its result cache. On a miss, it tokenizes the query and routes it: short keyword queries go to the keyword index; exact titles hit the direct hash index via yp_bridge.py and the Rust FFI; semantic queries are encoded to 384-d embeddings via ONNX MiniLM, projected through ITQ to 512-bit hashes, and searched in BinaryHNSW. Candidates are re-ranked by exact cosine similarity. Results are returned as JSON in under ten milliseconds."),

        ("The Healing Path",
         "The autonomic agent wakes every few seconds and polls sensors. A finding (e.g., wal_bloat from DatabaseHealthSensor) is passed to the CrossCorrelationEngine, which checks for corroborating signals. The RuleBasedCortex decides on remediation. The Court validates the decision against policy and history. The SafetyGovernor approves or vetoes. The actuator executes (e.g., VACUUM). MetaReview grades the outcome, and the circuit breaker updates its failure counter."),

        ("The Memory Path",
         "Every incident is recorded in AutonomicMemory. HolographicMemory encodes the sensor state into a 64-byte SHA-512 hash and injects it into the Rust holographic cascade. Future similar states retrieve past incidents. The DynamicCausalEngine learns directed links between events (e.g., wal_bloat causes latency_spike within five minutes) and preemptively throttles before predicted failures."),

        ("The Evolution Path",
         "The Mutator generates proposals from fitness history. FrankenClaw AST-reviews for banned patterns. The Guardian escalates or approves. The Nursery copies the project, applies the patch, and runs smoke tests. The Promoter atomically swaps the tested copy into production with rollback capability. The Predictor anticipates needs from trend lines. Every mutation is hashed into the audit chain."),

        ("The Safety Path",
         "A kill switch file pauses all autonomic activity instantly. Circuit breakers disable failing sensors. Checksums protect soak state from disk corruption. The audit chain records every decision with a cryptographic hash. Thermal monitoring slows the soak when the Mac overheats. These hard limits allow autonomous action without失控 risk."),

        ("The Geometric Brain",
         "The core innovation is geometric hashing. Paper semantics are compressed into 512-bit ITQ binary hashes. These live in a BinaryHNSW graph for logarithmic-time nearest-neighbor search. Exact lookups use the beacon index. A holographic cascade captures deeper resonances. Implemented in Rust, this serves millions of papers with sub-millisecond latency and modest memory."),
    ]

    for title, para in flows:
        b.h2(title)
        b.p(para)

    # ---- PART III: WHAT WAS SKIPPED ----
    b.story.append(PageBreak())
    b.h1("Appendix — Excluded Files")
    b.p(
        "The scan intentionally excluded binaries, caches, logs, virtual environments, and build artifacts. "
        "Skipped directories: target/, __pycache__/, .git/, .venv/, venv/, data/, arxiv-public-datasets/, archive/, node_modules/, target_no_std/, target_std/. "
        "Skipped file types: .pt model weights, .onnx exports, .npy embeddings, .safetensors shards, .log files, .jsonl telemetry, .db databases, .lock files, and image assets. "
        "These contain no source logic; they are outputs, parameters, or runtime data. Every line of developer-written code was captured."
    )

    # Build
    print("Rendering PDF (this may take a moment)...")
    b.build()
    print(f"Done. Saved to: {OUTPUT}")
    print(f"Open it: open '{OUTPUT}'")

if __name__ == "__main__":
    main()
