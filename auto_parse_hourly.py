#!/usr/bin/env python3
"""
auto_parse_hourly.py — Hourly PubMed/arXiv parser for Yellow Phoenix
Runs until 3M papers reached or 3 idle cycles pass.
"""
import os, sys, time, gzip, json, sqlite3
from pathlib import Path
from lxml import etree

TARGET = 3_000_000
DB_PATH = "/Users/mac/yellow_phoenix/data/phoenix_arxiv_1m.db"
PUBMED_DIR = Path("/Users/mac/yellow_phoenix/data/pubmed_baseline")
ARXIV_OAI_FILE = Path("/Users/mac/yellow_phoenix/data/arxiv-oai-metadata.json.gz")
SLEEP_SECS = 3600  # 1 hour
MAX_IDLE_CYCLES = 3


def get_db_count():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute("SELECT COUNT(*) FROM papers")
    total = c.fetchone()[0]
    c.execute("SELECT source, COUNT(*) FROM papers GROUP BY source")
    sources = dict(c.fetchall())
    conn.close()
    return total, sources


def parse_pubmed_file(fpath, conn):
    """Parse a single PubMed XML.gz. Returns count inserted. Skips malformed."""
    c = conn.cursor()
    inserted = 0
    batch = []
    try:
        with gzip.open(fpath, 'rb') as fh:
            for event, elem in etree.iterparse(fh, events=('end',), recover=True, huge_tree=True):
                if elem.tag is None or not (elem.tag == 'PubmedArticle' or elem.tag.endswith('}PubmedArticle')):
                    continue
                try:
                    pmid_els = elem.xpath('.//*[local-name()="PMID"]')
                    pmid = pmid_els[0].text if pmid_els else ''
                    title_els = elem.xpath('.//*[local-name()="ArticleTitle"]')
                    title = title_els[0].text.strip() if title_els and title_els[0].text else ''
                    abstract = ''.join(
                        (a.text or '') + ''.join((child.text or '') + (child.tail or '') for child in a.iter() if child is not a)
                        for a in elem.xpath('.//*[local-name()="AbstractText"]')
                    )
                    year = ''
                    year_els = elem.xpath('.//*[local-name()="Year"]')
                    if year_els and year_els[0].text:
                        year = year_els[0].text
                    if not pmid or not title:
                        elem.clear()
                        continue
                    batch.append((pmid, "pubmed_medline", title, '', year, "", abstract[:8000]))
                    if len(batch) >= 500:
                        c.executemany(
                            "INSERT OR IGNORE INTO papers (id, source, title, authors, year, categories, abstract) VALUES (?,?,?,?,?,?,?)",
                            batch
                        )
                        inserted += c.rowcount
                        batch.clear()
                except Exception:
                    pass
                elem.clear()
                while elem.getprevious() is not None:
                    del elem.getparent()[0]
        if batch:
            c.executemany(
                "INSERT OR IGNORE INTO papers (id, source, title, authors, year, categories, abstract) VALUES (?,?,?,?,?,?,?)",
                batch
            )
            inserted += c.rowcount
    except Exception as e:
        print(f"    [!] Malformed / skip {fpath.name}: {e}")
    return inserted


def parse_arxiv_oai(oai_file, conn):
    """Parse arxiv-oai-metadata.json.gz if it exists and has grown."""
    c = conn.cursor()
    inserted = 0
    batch = []
    try:
        with gzip.open(oai_file, 'rt', encoding='utf-8', errors='replace') as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    aid = rec.get('id', '').strip()
                    title = rec.get('title', '').replace('\n', ' ').strip()
                    authors = (rec.get('authors') or '').replace('\n', ' ')[:500]
                    abstract = rec.get('abstract', '').replace('\n', ' ')[:8000]
                    cats = ' '.join(rec.get('categories', []))[:200]
                    year = ''
                    versions = rec.get('versions_dates', [])
                    if versions:
                        try:
                            year = versions[0].split()[-1][:4]
                        except Exception:
                            year = ''
                    if not aid:
                        continue
                    batch.append((aid, "arxiv_oai_202608", title, authors, year, cats, abstract))
                    if len(batch) >= 500:
                        c.executemany(
                            "INSERT OR IGNORE INTO papers (id, source, title, authors, year, categories, abstract) VALUES (?,?,?,?,?,?,?)",
                            batch
                        )
                        inserted += c.rowcount
                        batch.clear()
                except Exception:
                    continue
        if batch:
            c.executemany(
                "INSERT OR IGNORE INTO papers (id, source, title, authors, year, categories, abstract) VALUES (?,?,?,?,?,?,?)",
                batch
            )
            inserted += c.rowcount
    except Exception as e:
        print(f"    [!] OAI parse error: {e}")
    return inserted


def main():
    print(f"{'='*60}")
    print("YELLOW PHOENIX — Hourly Auto-Parser")
    print(f"Target: {TARGET:,}  |  DB: {DB_PATH}")
    print(f"Sleep: {SLEEP_SECS//60} min  |  Max idle cycles: {MAX_IDLE_CYCLES}")
    print(f"{'='*60}\n")

    # Track which PubMed files we've already parsed
    parsed_pubmed = set()
    last_oai_size = 0
    idle_cycles = 0

    while True:
        cycle_start = time.time()
        total_before, sources_before = get_db_count()
        print(f"\n[{time.strftime('%Y-%m-%d %H:%M:%S')}] Starting cycle...")
        print(f"    Current: {total_before:,}  |  Gap: {max(0, TARGET - total_before):,}")

        conn = sqlite3.connect(DB_PATH)
        total_inserted_this_cycle = 0

        # 1. Parse new PubMed files
        if PUBMED_DIR.exists():
            pubmed_files = sorted(PUBMED_DIR.glob("pubmed26n*.xml.gz"))
            new_files = [f for f in pubmed_files if f.name not in parsed_pubmed]
            if new_files:
                print(f"    Found {len(new_files)} new PubMed file(s) to parse")
                for fpath in new_files:
                    n = parse_pubmed_file(fpath, conn)
                    total_inserted_this_cycle += n
                    parsed_pubmed.add(fpath.name)
                    print(f"      + {fpath.name}: +{n:,}")
            else:
                print(f"    No new PubMed files")

        # 2. Parse arXiv OAI if file grew
        if ARXIV_OAI_FILE.exists():
            current_size = ARXIV_OAI_FILE.stat().st_size
            if current_size > last_oai_size:
                print(f"    OAI file grew: {last_oai_size:,} -> {current_size:,} bytes")
                n = parse_arxiv_oai(ARXIV_OAI_FILE, conn)
                total_inserted_this_cycle += n
                print(f"      + OAI parse: +{n:,}")
                last_oai_size = current_size
            else:
                print(f"    OAI file unchanged ({current_size:,} bytes)")

        conn.commit()
        conn.close()

        # 3. Report
        total_after, sources_after = get_db_count()
        elapsed = time.time() - cycle_start
        print(f"\n    ------------------------------")
        print(f"    Added this cycle: {total_inserted_this_cycle:,}")
        print(f"    Total now: {total_after:,}")
        print(f"    Gap to 3M: {max(0, TARGET - total_after):,}")
        print(f"    Cycle time: {elapsed:.0f}s")
        for src, cnt in sorted(sources_after.items(), key=lambda x: x[0] or ''):
            print(f"      {src or 'NULL'}: {cnt:,}")
        print(f"    ------------------------------")

        # 4. Stop conditions
        if total_after >= TARGET:
            print(f"\n{'='*60}")
            print(f"[TARGET REACHED] {total_after:,} papers!")
            print(f"{'='*60}")
            sys.exit(0)

        if total_inserted_this_cycle == 0:
            idle_cycles += 1
            print(f"    [Idle cycle {idle_cycles}/{MAX_IDLE_CYCLES}]")
            if idle_cycles >= MAX_IDLE_CYCLES:
                print(f"\n[STOPPED] No new data for {MAX_IDLE_CYCLES} cycles.")
                print(f"Final count: {total_after:,}  |  Gap: {TARGET - total_after:,}")
                sys.exit(0)
        else:
            idle_cycles = 0

        # 5. Sleep
        sleep_remaining = max(0, SLEEP_SECS - elapsed)
        if sleep_remaining > 0:
            print(f"    Sleeping {sleep_remaining//60}m {sleep_remaining%60}s...\n")
            time.sleep(sleep_remaining)


if __name__ == "__main__":
    main()
