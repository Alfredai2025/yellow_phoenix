#!/usr/bin/env python3
"""Generate scripts/INDEX.md tagging every scripts/*.py as SYSTEMD / IMPORTED / MANUAL-ANCESTOR (Wave 4E)."""
import ast
import os
import subprocess
from pathlib import Path

ROOT = Path(os.environ.get("YP_BASE_DIR", "/root/yellow_phoenix"))
SCRIPTS = ROOT / "scripts"


def main():
    units = {}
    r = subprocess.run(["systemctl", "cat", "yp-*.service", "yp-*.timer"], capture_output=True, text=True, timeout=30)
    cur_unit = "?"
    for ln in (r.stdout or "").splitlines():
        if ln.startswith("# /etc/systemd/system/"):
            cur_unit = Path(ln[2:].strip()).name
        for tok in ln.replace('"', " ").split():
            if "scripts/" in tok and tok.endswith(".py"):
                units.setdefault(tok.split("scripts/", 1)[1], set()).add(cur_unit)

    py_files = sorted(SCRIPTS.glob("*.py"))
    # Map module name -> importers across repo (.py, excluding scripts/INDEX.md and __pycache__)
    mod_to_name = {p.stem: p.name for p in py_files}
    importers = {p.name: set() for p in py_files}
    for f in ROOT.rglob("*.py"):
        if "__pycache__" in f.parts or f.parent == SCRIPTS or ".backups" in f.parts:
            continue
        try:
            tree = ast.parse(f.read_text(encoding="utf-8", errors="replace"))
        except Exception:
            continue
        rel = str(f.relative_to(ROOT))
        for node in ast.walk(tree):
            mods = []
            if isinstance(node, ast.Import):
                mods = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                mods = [node.module] + [f"{node.module}.{a.name}" for a in node.names]
            for m in mods:
                parts = m.split(".")
                if len(parts) >= 2 and parts[0] == "scripts" and parts[1] in mod_to_name:
                    importers[mod_to_name[parts[1]]].add(rel)
                elif parts[0] in mod_to_name and len(parts) == 1:
                    importers[mod_to_name[parts[0]]].add(rel)

    lines = ["# Yellow Phoenix `scripts/` Toolbox Index (Wave 4E, auto-generated)", "",
             f"*{len(py_files)} Python scripts · tags: `SYSTEMD` (unit ExecStart), `IMPORTED` (static import), `MANUAL/ANCESTOR` (no static caller — audit before use; Option C: no auto-deletion)*", "",
             "| Script | Purpose (first docstring line) | Tag | Referenced by |", "|---|---|---|---|"]
    counts = {"SYSTEMD": 0, "IMPORTED": 0, "MANUAL/ANCESTOR": 0}
    for p in py_files:
        doc = ""
        try:
            doc = (ast.get_docstring(ast.parse(p.read_text(encoding="utf-8", errors="replace"))) or "").strip().splitlines()[0]
        except Exception:
            pass
        doc = doc.replace("|", "/")[:90]
        tags, refs = [], []
        if p.name in units:
            tags.append("SYSTEMD")
            refs.extend(sorted(units[p.name]))
        if importers[p.name]:
            tags.append("IMPORTED")
            refs.extend(sorted(importers[p.name])[:4])
        tag = " + ".join(tags) if tags else "MANUAL/ANCESTOR"
        counts["SYSTEMD" if "SYSTEMD" in tags else ("IMPORTED" if tags else "MANUAL/ANCESTOR")] += 1
        lines.append(f"| `{p.name}` | {doc} | {tag} | {', '.join(refs) if refs else '—'} |")
    lines += ["", f"Summary: SYSTEMD={counts['SYSTEMD']} · IMPORTED-only={counts['IMPORTED']} · MANUAL/ANCESTOR={counts['MANUAL/ANCESTOR']}", ""]
    out = SCRIPTS / "INDEX.md"
    out.write_text("\n".join(lines))
    print(f"INDEX_OK {out} total={len(py_files)} {counts}")


if __name__ == "__main__":
    main()
