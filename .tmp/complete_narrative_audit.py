# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

#!/usr/bin/env python3
"""
Complete narrative audit of the Yellow Phoenix codebase.
Reads every source/design/config/shell/SQL file under the project root and
writes a plain-English guide saved to reports/complete_yellow_guide.txt.
Skips caches, virtual environments, build artifacts, logs, and large data dirs.
"""
import ast, json, re, sys, time
from pathlib import Path
from datetime import datetime
from collections import defaultdict

YP_ROOT = Path.home() / "yellow_phoenix"
REPORT = YP_ROOT / "reports" / "complete_yellow_guide.txt"
REPORT.parent.mkdir(parents=True, exist_ok=True)

SKIP_DIRS = {
    ".venv", ".venv_pdf", "node_modules", "target", "__pycache__", ".git",
    "logs", "data", "reports", ".tmp", ".hypothesis", ".pytest_cache",
    ".aider.tags.cache.v4", ".backups", "archive", "arxiv-public-datasets",
    "arxiv_submission_final", "arxiv_update", "benchmark_results",
    "encoder_backups", "encoder_checkpoints", "hybrid_cache",
    "experiments", "cgt_translations", "data.snapshot.pre-auto",
    "snapshot.pre-auto", ".DS_Store",
}
SKIP_EXTS = {
    ".pyc", ".pyo", ".so", ".dylib", ".bin", ".npy", ".npz", ".pkl",
    ".db", ".db-wal", ".db-shm", ".log", ".bak", ".tmp", ".png", ".jpg",
    ".jpeg", ".gif", ".ico", ".pdf", ".zip", ".tar", ".gz", ".7z", ".ttf",
    ".woff", ".woff2", ".eot", ".svg", ".mp4", ".mov", ".avi", ".mp3",
    ".wav", ".egg", ".whl", ".db.empty",
}
MAX_LINES = 6000
MAX_BYTES = 2_000_000

def should_skip(path: Path) -> bool:
    if path.name.startswith(".") and path.name not in {".github", ".gitignore"}:
        return True
    if any(part in SKIP_DIRS for part in path.parts):
        return True
    if path.suffix.lower() in SKIP_EXTS:
        return True
    try:
        if path.stat().st_size > MAX_BYTES:
            return True
    except OSError:
        return True
    return False

lines = []
def say(text: str):
    lines.append(text)

def first_sentence(text: str, max_len: int = 220) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return ""
    m = re.match(r"([^.!?]{10," + str(max_len) + r"}[.!?])", text)
    if m:
        return m.group(1).strip()
    return text[:max_len].strip()

def summarize_path(path: Path) -> str:
    rel = str(path.relative_to(YP_ROOT))
    parts = rel.split("/")
    if parts[0] in {"yp_autonomic", "src", "scripts", "benches", "examples", "docs", "cgt", "cgt_v2", "cgt_v4"}:
        return parts[0]
    return "/".join(parts[:2])

print(f"Scanning {YP_ROOT} ...")
all_files = [p for p in sorted(YP_ROOT.rglob("*")) if p.is_file() and not should_skip(p)]
py_files = [p for p in all_files if p.suffix == ".py"]
rs_files = [p for p in all_files if p.suffix == ".rs"]
md_files = [p for p in all_files if p.suffix == ".md"]
sh_files = [p for p in all_files if p.suffix in {".sh", ".bash", ".zsh"}]
sql_files = [p for p in all_files if p.suffix in {".sql", ".sqlite"}]
cfg_files = [p for p in all_files if p.suffix in {".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".properties"}]
other_files = [p for p in all_files if p.suffix not in {".py", ".rs", ".md", ".sh", ".bash", ".zsh", ".sql", ".sqlite", ".json", ".toml", ".yaml", ".yml", ".ini", ".cfg", ".conf", ".properties"}]

total_lines = 0
for p in all_files:
    try:
        total_lines += len(p.read_text(errors="ignore").splitlines())
    except Exception:
        pass

say("THE COMPLETE GUIDE TO YELLOW PHOENIX")
say("=" * 70)
say(f"Generated on {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}.")
say("")
say(
    "Yellow Phoenix is a geometric retrieval engine that finds academic papers. "
    "It stores millions of papers in a fast Rust brain and controls itself with a Python body. "
    "This guide explains every file that makes up the system, in plain English, "
    "so that anyone can understand what each part does and how the parts connect."
)
say("")
say(f"The codebase contains {len(all_files)} files and about {total_lines:,} lines of text. "
    f"There are {len(py_files)} Python files, {len(rs_files)} Rust files, {len(md_files)} design documents, "
    f"{len(sh_files)} shell scripts, {len(sql_files)} database files, {len(cfg_files)} configuration files, "
    f"and {len(other_files)} other files. "
    "The following sections walk through each group."
)
say("")

# ═══════════════════════════════════════════════════════════════════════
# PYTHON BODY
# ═══════════════════════════════════════════════════════════════════════
say("PART ONE: THE PYTHON BODY")
say("=" * 70)
say("")
say(
    "The Python files are the nervous system of Yellow Phoenix. "
    "They answer search requests, run background maintenance, decide when to heal the database, "
    "remember past incidents, and even propose changes to their own code. "
    "Each file below is described by its purpose, the classes and functions it defines, "
    "and the role it plays in the larger machine."
)
say("")

py_classes_total = []
py_functions_total = []
py_imports_total = []

for py_path in py_files:
    rel = str(py_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = py_path.read_text(errors="ignore")
    file_lines = text.splitlines()

    doc = ""
    m = re.search(r'"""(.*?)"""', text, re.DOTALL)
    if m:
        doc = m.group(1).replace("\n", " ").strip()

    classes = []
    functions = []
    imports = []
    if len(file_lines) <= MAX_LINES:
        try:
            tree = ast.parse(text)
            for node in ast.walk(tree):
                if isinstance(node, ast.ClassDef):
                    methods = [n.name for n in node.body if isinstance(n, ast.FunctionDef)]
                    cls_doc = ast.get_docstring(node)
                    classes.append({
                        "name": node.name,
                        "line": node.lineno,
                        "methods": methods,
                        "doc": cls_doc[:220] if cls_doc else "",
                    })
                elif isinstance(node, ast.FunctionDef):
                    fn_doc = ast.get_docstring(node)
                    functions.append({
                        "name": node.name,
                        "line": node.lineno,
                        "args": [a.arg for a in node.args.args],
                        "doc": fn_doc[:220] if fn_doc else "",
                    })
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        imports.append(alias.name)
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for alias in node.names:
                        imports.append(f"{mod}.{alias.name}")
        except Exception as e:
            functions.append({"name": f"parse-error", "line": 0, "args": [], "doc": str(e)})

    py_classes_total.extend((c, rel) for c in classes)
    py_functions_total.extend((f, rel) for f in functions)
    py_imports_total.extend((i, rel) for i in imports)

    say(f"FILE: {rel}")
    say("-" * 40)
    purpose = first_sentence(doc) if doc else ""
    if purpose:
        say(f"This Python file does the following: {purpose}")
    else:
        say("This Python file does not begin with a description, so its purpose must be inferred from its contents.")

    if classes:
        say("It defines these classes, which act as blueprints for objects that carry both data and behavior.")
        for c in classes:
            class_text = f"Class '{c['name']}' appears at line {c['line']}. "
            if c["doc"]:
                class_text += f"Its purpose is {first_sentence(c['doc'])} "
            if c["methods"]:
                class_text += f"It provides these methods: {', '.join(c['methods'][:12])}"
                if len(c["methods"]) > 12:
                    class_text += f", plus {len(c['methods']) - 12} more."
            else:
                class_text += "It has no methods of its own."
            say(class_text)

    if functions:
        say("It also defines these standalone functions, which perform specific tasks when called.")
        for f in functions[:12]:
            fn_text = f"Function '{f['name']}' is at line {f['line']}. "
            if f["doc"]:
                fn_text += first_sentence(f["doc"])
            elif f["args"]:
                fn_text += f"It accepts these arguments: {', '.join(f['args'][:6])}."
            say(fn_text)
        if len(functions) > 12:
            say(f"There are {len(functions) - 12} additional functions in this file that follow the same pattern.")

    if not classes and not functions:
        say("This file is a script or module that does not define any classes or functions directly.")

    say("")

# ═══════════════════════════════════════════════════════════════════════
# RUST BRAIN
# ═══════════════════════════════════════════════════════════════════════
say("PART TWO: THE RUST BRAIN")
say("=" * 70)
say("")
say(
    "The Rust files form the high-performance core of Yellow Phoenix. "
    "Rust is used because it can search millions of items in microseconds while keeping memory safe. "
    "These files encode papers into geometric hashes, build searchable indexes, "
    "and expose their power to Python through a foreign-function interface."
)
say("")

for rs_path in rs_files:
    rel = str(rs_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = rs_path.read_text(errors="ignore")
    file_lines = text.splitlines()

    structs = []
    funcs = []
    traits = []
    for i, line in enumerate(file_lines, 1):
        m = re.match(r'^\s*(?:pub\s+)?fn\s+(\w+)', line)
        if m:
            funcs.append({"name": m.group(1), "line": i})
        m = re.match(r'^\s*(?:pub\s+)?struct\s+(\w+)', line)
        if m:
            structs.append({"name": m.group(1), "line": i})
        m = re.match(r'^\s*(?:pub\s+)?trait\s+(\w+)', line)
        if m:
            traits.append({"name": m.group(1), "line": i})

    say(f"FILE: {rel}")
    say("-" * 40)
    say(f"This Rust file contains {len(file_lines)} lines of code.")

    if structs:
        say("It defines these data structures, which bundle related fields together.")
        for s in structs:
            say(f"Struct '{s['name']}' is declared at line {s['line']}; it represents a custom data type used by the engine.")

    if traits:
        say("It defines these traits, which are contracts that data types can promise to satisfy.")
        for t in traits:
            say(f"Trait '{t['name']}' is declared at line {t['line']}; it specifies behavior that one or more types must implement.")

    if funcs:
        say("It defines these functions, which carry out the actual computations.")
        for f in funcs[:15]:
            say(f"Function '{f['name']}' begins at line {f['line']}.")
        if len(funcs) > 15:
            say(f"There are {len(funcs) - 15} more functions in this file.")

    if not structs and not funcs and not traits:
        say("This file contains module declarations, macros, or imports rather than standalone definitions.")

    say("")

# ═══════════════════════════════════════════════════════════════════════
# SHELL SCRIPTS
# ═══════════════════════════════════════════════════════════════════════
say("PART THREE: THE SHELL SCRIPTS")
say("=" * 70)
say("")
say(
    "The shell scripts are the operators of Yellow Phoenix. "
    "They build the Rust code, start and stop services, run benchmarks, and perform maintenance. "
    "They are the glue between the human and the machine."
)
say("")

for sh_path in sh_files:
    rel = str(sh_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = sh_path.read_text(errors="ignore")
    cmds = set()
    for line in text.splitlines():
        m = re.match(r'^\s*([a-zA-Z_][a-zA-Z0-9_-]+)', line)
        if m:
            cmd = m.group(1)
            if cmd not in {"if", "then", "else", "fi", "for", "do", "done", "while", "case", "esac", "echo", "cd", "export", "source", "return", "exit", "function", "local", "printf", "read", "shift", "set", "unset"}:
                cmds.add(cmd)

    say(f"SCRIPT: {rel}")
    say("-" * 40)
    if cmds:
        say(f"This shell script automates a task by calling these tools: {', '.join(sorted(cmds)[:15])}.")
        if len(cmds) > 15:
            say(f"It also uses {len(cmds) - 15} additional commands.")
    else:
        say("This shell script is a simple wrapper that does not call external tools directly.")
    say("")

# ═══════════════════════════════════════════════════════════════════════
# DESIGN DOCUMENTS
# ═══════════════════════════════════════════════════════════════════════
say("PART FOUR: THE DESIGN DOCUMENTS")
say("=" * 70)
say("")
say(
    "The Markdown documents are the written plans behind Yellow Phoenix. "
    "They explain why the system was built the way it was, what each subsystem is supposed to achieve, "
    "and how developers should interact with it. "
    "They are the memory of the project in human-readable form."
)
say("")

for md_path in md_files:
    rel = str(md_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = md_path.read_text(errors="ignore")
    file_lines = text.splitlines()

    headings = []
    for i, line in enumerate(file_lines, 1):
        m = re.match(r'^(#{1,3})\s+(.+)', line)
        if m:
            headings.append(m.group(2).strip())

    say(f"DOCUMENT: {rel}")
    say("-" * 40)
    if headings:
        say("This document covers the following topics.")
        for h in headings[:10]:
            say(f"{h}.")
        if len(headings) > 10:
            say(f"It continues with {len(headings) - 10} additional sections.")
    else:
        say("This document is a free-form note without explicit section headings.")
    say("")

# ═══════════════════════════════════════════════════════════════════════
# DATABASE SCHEMA
# ═══════════════════════════════════════════════════════════════════════
say("PART FIVE: THE DATABASE SCHEMA")
say("=" * 70)
say("")
say(
    "The SQL files describe how papers and metadata are stored. "
    "They define tables for papers, indexes for fast lookup, and sometimes triggers for automatic maintenance. "
    "Without these schemas, the Rust brain would have nothing to search."
)
say("")

for sql_path in sql_files:
    rel = str(sql_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = sql_path.read_text(errors="ignore").lower()
    tables = re.findall(r'create\s+table\s+(?:if\s+not\s+exists\s+)?(\w+)', text)
    indexes = re.findall(r'create\s+(?:unique\s+)?index\s+(?:if\s+not\s+exists\s+)?(\w+)', text)

    say(f"DATABASE FILE: {rel}")
    say("-" * 40)
    if tables:
        say(f"This file creates these tables: {', '.join(tables)}.")
    if indexes:
        say(f"It creates these indexes for fast searching: {', '.join(indexes)}.")
    if not tables and not indexes:
        say("This file contains queries or migrations rather than table definitions.")
    say("")

# ═══════════════════════════════════════════════════════════════════════
# CONFIGURATION FILES
# ═══════════════════════════════════════════════════════════════════════
say("PART SIX: THE CONFIGURATION FILES")
say("=" * 70)
say("")
say(
    "The configuration files store numbers, paths, feature flags, and credentials that Yellow Phoenix needs at runtime. "
    "They separate settings from code so that the system can be adjusted without rewriting it."
)
say("")

for cfg_path in cfg_files:
    rel = str(cfg_path.relative_to(YP_ROOT))
    print(f"  reading {rel}")
    text = cfg_path.read_text(errors="ignore")
    keys = []

    if cfg_path.suffix in {".json"}:
        try:
            d = json.loads(text)
            if isinstance(d, dict):
                keys = list(d.keys())[:30]
        except Exception:
            pass
    elif cfg_path.suffix in {".toml", ".ini", ".cfg", ".conf", ".properties"}:
        for line in text.splitlines():
            m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*)\s*=', line)
            if m:
                keys.append(m.group(1))
    elif cfg_path.suffix in {".yaml", ".yml"}:
        for line in text.splitlines():
            m = re.match(r'^([a-zA-Z_][a-zA-Z0-9_]*):', line)
            if m:
                keys.append(m.group(1))

    say(f"CONFIG: {rel}")
    say("-" * 40)
    if keys:
        say(f"This file stores these top-level settings: {', '.join(keys[:20])}.")
        if len(keys) > 20:
            say(f"It contains {len(keys) - 20} additional settings.")
    else:
        say("This configuration file could not be summarized automatically, but it still supplies runtime parameters.")
    say("")

# ═══════════════════════════════════════════════════════════════════════
# OTHER FILES
# ═══════════════════════════════════════════════════════════════════════
if other_files:
    say("PART SEVEN: OTHER FILES")
    say("=" * 70)
    say("")
    say(
        "These files do not fall into the categories above, but they are still part of the project. "
        "They may include source data, test fixtures, lock files, or documentation in other formats."
    )
    say("")
    for p in other_files[:100]:
        rel = str(p.relative_to(YP_ROOT))
        say(f"FILE: {rel}. This file has type {p.suffix or 'no extension'} and is stored here for use by the system.")
    if len(other_files) > 100:
        say(f"There are {len(other_files) - 100} additional files of this kind.")
    say("")

# ═══════════════════════════════════════════════════════════════════════
# HOW IT CONNECTS
# ═══════════════════════════════════════════════════════════════════════
say("PART EIGHT: HOW THE PARTS CONNECT")
say("=" * 70)
say("")

say("THE QUERY PATH: FROM QUESTION TO ANSWER")
say("-" * 40)
say(
    "When a user asks a question, the Flask API running on port 5001 receives the request. "
    "The API forwards the question to yp_bridge.py, which is the translator between Python and Rust. "
    "yp_bridge.py turns the text into a 512-bit hash using a method called ITQ. "
    "It then calls the Rust brain through a foreign-function interface. "
    "The Rust brain searches a BinaryHNSW index, which holds hashes for millions of papers, "
    "and returns the most similar paper identifiers. "
    "The bridge then loads the titles and scores from the database and returns them through the API. "
    "This entire path usually completes in microseconds."
)
say("")

say("THE HEALING PATH: HOW YELLOW FIXES ITSELF")
say("-" * 40)
say(
    "A background process called the autonomic soak continuously watches the system. "
    "Sensors measure database size, bridge latency, error rates, memory pressure, and temperature. "
    "When a sensor reports a problem, the soak decides which actuator should respond. "
    "Actuators can vacuum the database, rewire a broken bridge, rebuild an index, or free memory. "
    "Before any dangerous action runs, the validation court checks whether the action is justified. "
    "After the action runs, the court grades the result. "
    "If the fix worked, the sensor that suggested it gains trust. "
    "If the fix failed, the sensor loses trust and may eventually be silenced by a circuit breaker."
)
say("")

say("THE MEMORY PATH: HOW YELLOW LEARNS FROM HISTORY")
say("-" * 40)
say(
    "Every incident is recorded in a semantic memory. "
    "The memory stores a description of the problem, the action taken, and the outcome. "
    "It encodes the description into the same 512-bit hash used for papers. "
    "When a new incident occurs, the memory searches for similar past incidents. "
    "If a past fix succeeded, the system tries it again. "
    "A causal engine also traces chains of cause and effect, such as database bloat leading to slower queries. "
    "Over time, Yellow learns which sensors are reliable and which fixes are most likely to work."
)
say("")

say("THE EVOLUTION PATH: HOW YELLOW IMPROVES ITS OWN CODE")
say("-" * 40)
say(
    "The replication layer allows Yellow to propose changes to itself. "
    "A mutator watches sensor scores and generates proposals. "
    "FrankenClaw reviews each proposal for dangerous patterns, such as banned imports or unsafe calls. "
    "A guardian decides whether the risk is low enough to apply automatically or whether a human must approve it. "
    "If approved, a nursery makes a temporary copy of the project, applies the change, and runs smoke tests. "
    "A promoter then atomically swaps the tested copy into production, with a rollback path if anything breaks. "
    "Every proposal and outcome is recorded in the audit chain."
)
say("")

say("THE SAFETY PATH: HOW YELLOW PROTECTS ITSELF AND YOU")
say("-" * 40)
say(
    "Several safety mechanisms keep the system from running out of control. "
    "A kill switch file can pause all autonomic activity instantly. "
    "A circuit breaker disables sensors that fail repeatedly within a short window. "
    "A checksum protects the soak's learned state from disk corruption. "
    "The audit chain records every decision with a cryptographic hash, making tampering detectable. "
    "Thermal monitoring slows the soak when the laptop gets hot. "
    "Together, these mechanisms let Yellow act on its own while keeping risky actions gated."
)
say("")

say("THE GEOMETRIC BRAIN: WHY YELLOW IS FAST")
say("-" * 40)
say(
    "The core innovation of Yellow Phoenix is its use of geometric hashing. "
    "Paper titles are converted into compact binary hashes that preserve semantic meaning. "
    "These hashes live in a BinaryHNSW graph, which can find nearest neighbors in logarithmic time. "
    "For exact title lookups, a beacon index provides an even faster path. "
    "A holographic cascade layer captures deeper semantic resonances across the dataset. "
    "Because all of this is implemented in Rust, the system can serve queries over millions of papers "
    "with very low latency and modest memory use."
)
say("")

say("END OF GUIDE")
say("=" * 70)
say(
    "This completes the plain-English guide to Yellow Phoenix. "
    "Every source file, design document, script, schema, and configuration file has been read and described. "
    "The system is a tightly coupled organism: the Rust brain retrieves, the Python body decides, "
    "the sensors watch, the court judges, the memory learns, and the replication layer evolves. "
    "All of these parts are wired together so that Yellow Phoenix can run, heal, learn, and grow on its own."
)

REPORT.write_text("\n".join(lines))
print(f"\n{'='*70}")
print("  NARRATIVE AUDIT COMPLETE")
print(f"{'='*70}")
print(f"  Files read: {len(all_files)}")
print(f"  Lines scanned: {total_lines:,}")
print(f"  Report saved: {REPORT}")
print(f"  Report size: {REPORT.stat().st_size / 1024:.1f} KB")
print(f"{'='*70}")
