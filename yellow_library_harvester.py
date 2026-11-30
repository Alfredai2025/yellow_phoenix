#!/usr/bin/env python3
"""
yellow_library_harvester.py
Downloads real arXiv PDFs + extracts text for the Yellow Phoenix library.
Focused on the user-supplied category/topic priorities (P0-P4).
Does NOT touch /root/harvest/current/ or papers.db.
"""
import os
import sys
import json
import time
import sqlite3
import hashlib
import requests
import subprocess
from datetime import datetime
from pathlib import Path

BASE_DIR = "/root/harvest/yellow_library"
PDF_DIR = os.path.join(BASE_DIR, "pdfs")
TXT_DIR = os.path.join(BASE_DIR, "text")
META_DIR = os.path.join(BASE_DIR, "meta")
DB_PATH = os.path.join(BASE_DIR, "library.db")
LOG_PATH = os.path.join(BASE_DIR, "harvester.log")
PROGRESS_PATH = os.path.join(BASE_DIR, "progress.json")

MAX_DISK_GB = 18.0          # pause when total Yellow library usage reaches this
SLEEP_PDF = 1.0             # be polite to arXiv
SLEEP_API = 0.4
BATCH_SIZE = 100

# Per-priority caps (real PDFs). Adjust as needed.
PRIORITY_TARGETS = {
    "P0": 4000,
    "P1": 2500,
    "P2": 2500,
    "P3": 1500,
    "P4": 1500,
}

PRIORITY_ORDER = ["P0", "P1", "P2", "P3", "P4"]

GROUPS = [
    # P0 — core engine competency
    {"priority": "P0", "name": "Retrieval & Search",
     "categories": ["cs.IR", "cs.DB", "cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.RO", "cs.NE"]},
    {"priority": "P0", "name": "Embeddings & Representations",
     "categories": ["cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.IR", "cs.NE"]},
    {"priority": "P0", "name": "Benchmarking",
     "categories": ["cs.IR", "cs.DB", "cs.LG", "cs.AI", "cs.CL", "cs.CV", "cs.RO", "cs.NE"]},

    # P1 — Yellow's differentiation
    {"priority": "P1", "name": "Geometric Algebra & Math",
     "categories": ["math-ph", "math.DG", "math.GT", "math.GR", "math.RA", "math.SP",
                    "cs.CG", "cs.DM", "cs.SC"]},
    {"priority": "P1", "name": "Number Theory & Combinatorics",
     "categories": ["math.NT", "math.CO", "cs.DM", "cs.CC"]},
    {"priority": "P1", "name": "Information Theory & Coding",
     "categories": ["cs.IT", "math.IT", "cs.CR", "cs.DC"]},

    # P2 — production deployment
    {"priority": "P2", "name": "LLMs & Transformers",
     "categories": ["cs.CL", "cs.LG", "cs.AI", "cs.CV", "cs.RO", "cs.NE"]},
    {"priority": "P2", "name": "Hardware & Edge Computing",
     "categories": ["cs.AR", "cs.ET", "cs.OS", "cs.DC", "eess.SP", "eess.SY", "eess.AS", "eess.IV"]},
    {"priority": "P2", "name": "Database & Storage Systems",
     "categories": ["cs.DB", "cs.OS", "cs.DC"]},

    # P3 — autopoiesis & hardening
    {"priority": "P3", "name": "Autonomous Systems & Agents",
     "categories": ["cs.AI", "cs.RO", "cs.LG", "cs.SY", "cs.CY"]},
    {"priority": "P3", "name": "Security & Cryptography",
     "categories": ["cs.CR", "cs.SE", "cs.CY"]},
    {"priority": "P3", "name": "Compiler & Systems Optimization",
     "categories": ["cs.PL", "cs.OS", "cs.AR", "cs.PF"]},

    # P4 — long-term cross-pollination
    {"priority": "P4", "name": "Quantum Computing",
     "categories": ["quant-ph", "cs.ET", "cs.CC"]},
    {"priority": "P4", "name": "Physics & Cosmology",
     "categories": ["physics.gen-ph", "gr-qc", "hep-th", "astro-ph.CO", "astro-ph.HE",
                    "astro-ph.IM", "physics.pop-ph", "physics.space-ph"]},
    {"priority": "P4", "name": "Biology & Neuroscience",
     "categories": ["q-bio.BM", "q-bio.CB", "q-bio.GN", "q-bio.MN", "q-bio.NC",
                    "q-bio.OT", "q-bio.PE", "q-bio.QM", "q-bio.SC", "q-bio.TO", "cs.CY", "cs.HC"]},
    {"priority": "P4", "name": "Philosophy of Mind & AI",
     "categories": ["cs.CY", "cs.AI", "q-bio.NC"]},
    {"priority": "P4", "name": "Economics & Game Theory",
     "categories": ["cs.GT", "q-fin.ST", "q-fin.EC", "q-fin.GN", "econ.TH", "econ.EM"]},
]

# Date windows: 6-month chunks from 2020-01 to 2026-12
DATE_WINDOWS = []
for year in range(2020, 2027):
    for start_month, end_month in [(1, 6), (7, 12)]:
        start = f"{year}{start_month:02d}01"
        end = f"{year}{end_month:02d}{[31,28,31,30,31,30,31,31,30,31,30,31][end_month-1]}"
        DATE_WINDOWS.append((start, end))


def log(msg):
    line = f"[{datetime.now().isoformat()}] {msg}"
    print(line, flush=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def init_db():
    os.makedirs(BASE_DIR, exist_ok=True)
    os.makedirs(PDF_DIR, exist_ok=True)
    os.makedirs(TXT_DIR, exist_ok=True)
    os.makedirs(META_DIR, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.execute('''CREATE TABLE IF NOT EXISTS papers (
        id TEXT PRIMARY KEY,
        source TEXT,
        title TEXT,
        authors TEXT,
        year INTEGER,
        categories TEXT,
        abstract TEXT,
        pdf_url TEXT,
        pdf_path TEXT,
        txt_path TEXT,
        meta_path TEXT,
        content_hash TEXT,
        downloaded_at TEXT,
        topic TEXT,
        priority TEXT,
        status TEXT DEFAULT 'pending'
    )''')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_status ON papers(status)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_priority ON papers(priority)')
    conn.execute('CREATE INDEX IF NOT EXISTS idx_topic ON papers(topic)')
    conn.commit()
    conn.close()


def folder_size_gb(path):
    total = 0
    if not os.path.exists(path):
        return 0.0
    for dirpath, dirnames, filenames in os.walk(path):
        for f in filenames:
            fp = os.path.join(dirpath, f)
            if os.path.exists(fp):
                total += os.path.getsize(fp)
    return total / (1024**3)


def disk_usage_gb():
    return folder_size_gb(BASE_DIR)


def count_by_priority(priority):
    conn = sqlite3.connect(DB_PATH)
    c = conn.execute("SELECT COUNT(*) FROM papers WHERE status='downloaded' AND priority=?", (priority,))
    n = c.fetchone()[0]
    conn.close()
    return n


def already_downloaded(paper_id):
    conn = sqlite3.connect(DB_PATH)
    c = conn.execute("SELECT 1 FROM papers WHERE id=? AND status='downloaded'", (paper_id,))
    exists = c.fetchone() is not None
    conn.close()
    return exists


def download_pdf(url, save_path):
    try:
        r = requests.get(url, stream=True, timeout=60)
        if r.status_code == 200:
            with open(save_path, "wb") as f:
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
            return True
    except Exception as e:
        log(f"DL error {url}: {e}")
    return False


def extract_text(pdf_path, txt_path):
    try:
        result = subprocess.run(
            ["pdftotext", "-layout", pdf_path, txt_path],
            capture_output=True, text=True, timeout=120
        )
        return result.returncode == 0 and os.path.exists(txt_path) and os.path.getsize(txt_path) > 200
    except Exception as e:
        log(f"Extract error {pdf_path}: {e}")
    return False


def fetch_arxiv(cat, start, date_start, date_end):
    url = (f"http://export.arxiv.org/api/query?search_query=cat:{cat}+AND+submittedDate:[{date_start}+TO+{date_end}]"
           f"&start={start}&max_results={BATCH_SIZE}&sortBy=submittedDate&sortOrder=ascending")
    try:
        r = requests.get(url, timeout=60)
        text = r.text
        if "<entry>" not in text:
            return []
        entries_raw = text.split("<entry>")[1:]
        entries = []
        for entry in entries_raw:
            def get_tag(tag):
                s = entry.find(f"<{tag}>")
                e = entry.find(f"</{tag}>")
                return entry[s + len(tag) + 2:e] if s != -1 and e != -1 else ""
            id_full = get_tag("id")
            if not id_full:
                continue
            arxiv_id = id_full.split("/")[-1]
            if "v" in arxiv_id:
                arxiv_id = arxiv_id.split("v")[0]
            title = get_tag("title")
            summary = get_tag("summary")
            authors = ", ".join([a[a.find(">") + 1:a.find("</name>")] for a in entry.split("<author>")[1:]])
            cats = " ".join([c.split('"')[1] for c in entry.split('<category term="')[1:]])
            year = int(get_tag("published")[:4]) if get_tag("published") else 0
            pdf_url = f"http://arxiv.org/pdf/{arxiv_id}.pdf"
            entries.append({
                "id": f"arxiv_{arxiv_id}",
                "source": "arxiv",
                "title": title,
                "authors": authors,
                "year": year,
                "categories": cats,
                "abstract": summary,
                "pdf_url": pdf_url,
            })
        return entries
    except Exception as e:
        log(f"arXiv fetch error {cat} {date_start}-{date_end} start={start}: {e}")
        return []


def process_paper(paper, topic, priority):
    paper_id = paper["id"]
    if already_downloaded(paper_id):
        return True, "already_downloaded"

    pdf_path = os.path.join(PDF_DIR, f"{paper_id}.pdf")
    txt_path = os.path.join(TXT_DIR, f"{paper_id}.txt")
    meta_path = os.path.join(META_DIR, f"{paper_id}.json")

    if not download_pdf(paper["pdf_url"], pdf_path):
        return False, "download_failed"

    if not extract_text(pdf_path, txt_path):
        os.remove(pdf_path) if os.path.exists(pdf_path) else None
        return False, "extract_failed"

    with open(meta_path, "w") as f:
        json.dump(paper, f)

    try:
        with open(txt_path, "rb") as f:
            sample = f.read(65536)
        content_hash = hashlib.sha256(sample).hexdigest()[:16]
    except Exception:
        content_hash = ""

    conn = sqlite3.connect(DB_PATH)
    conn.execute('''INSERT OR IGNORE INTO papers
        (id, source, title, authors, year, categories, abstract, pdf_url, pdf_path, txt_path, meta_path, content_hash, downloaded_at, topic, priority, status)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)''',
        (paper_id, paper["source"], paper["title"], paper["authors"], paper["year"],
         paper["categories"], paper["abstract"], paper["pdf_url"], pdf_path, txt_path, meta_path,
         content_hash, datetime.now().isoformat(), topic, priority, "downloaded"))
    conn.commit()
    conn.close()

    return True, "downloaded"


def load_progress():
    if os.path.exists(PROGRESS_PATH):
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    return {"priority_idx": 0, "group_idx": 0, "cat_idx": 0, "window_idx": 0, "start": 0}


def save_progress(p):
    with open(PROGRESS_PATH, "w") as f:
        json.dump(p, f)


def main():
    init_db()
    progress = load_progress()
    log("Yellow Library harvester started. Downloads real PDFs + extracts text.")
    log(f"Base dir: {BASE_DIR}")
    log(f"Disk pause threshold: {MAX_DISK_GB} GB")

    while True:
        # Check disk
        used_gb = disk_usage_gb()
        if used_gb >= MAX_DISK_GB:
            log(f"DISK PAUSE: Yellow library using {used_gb:.2f} GB >= {MAX_DISK_GB} GB. "
                f"Move or sync files off droplet, then restart. Sleeping 60s.")
            time.sleep(60)
            continue

        # Determine current priority
        p_idx = progress["priority_idx"]
        if p_idx >= len(PRIORITY_ORDER):
            log("All priorities completed. Stopping.")
            break
        priority = PRIORITY_ORDER[p_idx]

        # Check target for this priority
        if count_by_priority(priority) >= PRIORITY_TARGETS[priority]:
            log(f"TARGET REACHED for {priority}: {PRIORITY_TARGETS[priority]} papers. Moving to next priority.")
            progress["priority_idx"] += 1
            progress["group_idx"] = 0
            progress["cat_idx"] = 0
            progress["window_idx"] = 0
            progress["start"] = 0
            save_progress(progress)
            continue

        # Filter groups for this priority
        groups = [g for g in GROUPS if g["priority"] == priority]
        g_idx = progress["group_idx"]
        if g_idx >= len(groups):
            # Should not happen if target reached, but handle gracefully
            progress["priority_idx"] += 1
            progress["group_idx"] = 0
            progress["cat_idx"] = 0
            progress["window_idx"] = 0
            progress["start"] = 0
            save_progress(progress)
            continue
        group = groups[g_idx]

        c_idx = progress["cat_idx"]
        if c_idx >= len(group["categories"]):
            progress["group_idx"] += 1
            progress["cat_idx"] = 0
            progress["window_idx"] = 0
            progress["start"] = 0
            save_progress(progress)
            continue
        cat = group["categories"][c_idx]

        w_idx = progress["window_idx"]
        if w_idx >= len(DATE_WINDOWS):
            progress["cat_idx"] += 1
            progress["window_idx"] = 0
            progress["start"] = 0
            save_progress(progress)
            continue
        window = DATE_WINDOWS[w_idx]
        start = progress["start"]

        log(f"[{priority}] {group['name']} | {cat} | window {window[0]}-{window[1]} start={start} | "
            f"disk={used_gb:.2f}GB | downloaded={count_by_priority(priority)}/{PRIORITY_TARGETS[priority]}")

        papers = fetch_arxiv(cat, start, window[0], window[1])
        time.sleep(SLEEP_API)

        if not papers:
            # Move to next window
            progress["window_idx"] += 1
            progress["start"] = 0
            save_progress(progress)
            time.sleep(2)
            continue

        success = 0
        skipped = 0
        failed = 0
        for paper in papers:
            if disk_usage_gb() >= MAX_DISK_GB:
                log(f"DISK PAUSE mid-batch: {disk_usage_gb():.2f} GB used. Pausing.")
                break
            ok, status = process_paper(paper, group["name"], priority)
            if status == "already_downloaded":
                skipped += 1
            elif ok:
                success += 1
            else:
                failed += 1
            time.sleep(SLEEP_PDF)

        log(f"Batch done: {success} new, {skipped} already had, {failed} failed | total {count_by_priority(priority)}/{PRIORITY_TARGETS[priority]}")

        # If we paused mid-batch due to disk, do not advance progress; loop will sleep
        if disk_usage_gb() >= MAX_DISK_GB:
            continue

        # Advance start
        progress["start"] += len(papers)
        save_progress(progress)

        # If fewer than BATCH_SIZE results, end of window
        if len(papers) < BATCH_SIZE:
            progress["window_idx"] += 1
            progress["start"] = 0
            save_progress(progress)
            time.sleep(2)
            continue

    log("Harvester finished.")


if __name__ == "__main__":
    main()
