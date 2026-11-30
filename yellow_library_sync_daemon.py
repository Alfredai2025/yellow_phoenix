#!/usr/bin/env python3
"""
yellow_library_sync_daemon.py
Runs on Mac.
- Pulls .txt + .json from droplet every 5 minutes via rsync over SSH.
- Feeds new papers into Yellow's live mesh (MiniLM embed -> ITQ hash -> Rust insert).
- Moves successfully processed files to processed/.
"""
import os
import sys
import json
import time
import shutil
import logging
import subprocess
import numpy as np
from pathlib import Path
from datetime import datetime

YP_ROOT = os.path.expanduser("~/yellow_phoenix")
os.chdir(YP_ROOT)
sys.path.insert(0, YP_ROOT)

from yp_bridge import RustBridge, ITQHasher, _stable_id

# The live Rust mesh expects 256-bit (32-byte) PAPs. The active 512-bit encoder
# is incompatible with the current FFI, so we explicitly use the frozen 256-bit fallback.
ITQ_256_PATH = os.path.join(YP_ROOT, "itq_model_256.npz")

BASE_DIR = Path("/Users/mac/yellow_library")
INCOMING_TEXT = BASE_DIR / "incoming" / "text"
INCOMING_META = BASE_DIR / "incoming" / "meta"
PROCESSED_TEXT = BASE_DIR / "processed" / "text"
PROCESSED_META = BASE_DIR / "processed" / "meta"
ARCHIVE_DIR = BASE_DIR / "archive"
LOG_DIR = BASE_DIR / "logs"
LOG_PATH = LOG_DIR / "sync_daemon.log"

DROPLET_TEXT = "droplet:/root/harvest/yellow_library/text/"
DROPLET_META = "droplet:/root/harvest/yellow_library/meta/"

PULL_INTERVAL_SECONDS = 300   # 5 minutes
FEED_INTERVAL_SECONDS = 30
RSYNC_TIMEOUT = 120

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    handlers=[
        logging.FileHandler(LOG_PATH),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger("yellow_library_sync")


def ensure_dirs():
    for d in [INCOMING_TEXT, INCOMING_META, PROCESSED_TEXT, PROCESSED_META, ARCHIVE_DIR, LOG_DIR]:
        d.mkdir(parents=True, exist_ok=True)


def run_rsync(src, dst):
    """Pull files from droplet to local dst via rsync over SSH config Host 'droplet'."""
    cmd = ["rsync", "-avz", "--timeout", "60", "--delete", src, str(dst) + "/"]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=RSYNC_TIMEOUT)
        if result.returncode != 0:
            log.error(f"rsync failed: {result.stderr.strip()}")
            return False
        # Count transferred files from stdout lines
        transferred = [line for line in result.stdout.splitlines() if line.endswith(".txt") or line.endswith(".json")]
        if transferred:
            log.info(f"Pulled {len(transferred)} files from {src}")
        return True
    except subprocess.TimeoutExpired:
        log.error("rsync timed out")
        return False
    except Exception as e:
        log.error(f"rsync exception: {e}")
        return False


def pull_from_droplet():
    ok1 = run_rsync(DROPLET_TEXT, INCOMING_TEXT)
    ok2 = run_rsync(DROPLET_META, INCOMING_META)
    return ok1 and ok2


def load_bridge():
    log.info("Loading Yellow Rust bridge + 256-bit encoder (one-time)...")
    bridge = RustBridge()
    if not bridge.has_mesh:
        raise RuntimeError("Rust mesh not available")
    hasher = ITQHasher(ITQ_256_PATH)
    # Warm up encoder
    _ = hasher.encode("warmup")
    log.info("Bridge ready.")
    return bridge, hasher


def process_incoming(bridge, hasher):
    text_files = sorted(INCOMING_TEXT.glob("*.txt"))
    if not text_files:
        return 0, 0

    processed = 0
    failed = 0
    for txt_path in text_files:
        paper_id = txt_path.stem          # e.g. arxiv_1234.5678
        meta_path = INCOMING_META / f"{paper_id}.json"
        if not meta_path.exists():
            log.debug(f"Waiting for metadata: {paper_id}")
            continue

        try:
            text = txt_path.read_text(encoding="utf-8", errors="ignore")
            meta = json.loads(meta_path.read_text(encoding="utf-8", errors="ignore"))
            title = meta.get("title", paper_id)
            year = meta.get("year", 0)
            categories = meta.get("categories", "")

            if len(text.strip()) < 200:
                log.warning(f"Skipping short text: {paper_id}")
                shutil.move(str(txt_path), str(PROCESSED_TEXT / txt_path.name))
                shutil.move(str(meta_path), str(PROCESSED_META / meta_path.name))
                continue

            bits = hasher.encode(text)
            hash_bytes = bytes(np.packbits(bits))
            pid_u64 = _stable_id(paper_id)

            # Insert into unified live mesh (title + 64-char hex PAP)
            rc = bridge.populate_unified_mesh([(title, hash_bytes.hex())])
            # Also insert into static mesh using 256-bit PAP for backward compatibility
            static_rc = bridge.insert(pid_u64, hash_bytes, col_id=None, title=title)

            if rc < 0:
                log.warning(f"Unified insert returned {rc} for {paper_id}; will retry")
                failed += 1
                continue

            # Move to processed
            shutil.move(str(txt_path), str(PROCESSED_TEXT / txt_path.name))
            shutil.move(str(meta_path), str(PROCESSED_META / meta_path.name))
            log.info(f"Inserted {paper_id} | title={title[:60]} | year={year} | cats={categories[:40]}")
            processed += 1

        except Exception as e:
            log.error(f"Failed to process {paper_id}: {e}")
            failed += 1

    return processed, failed


def main():
    ensure_dirs()
    log.info("=" * 60)
    log.info("Yellow Library sync daemon starting")
    log.info(f"Pull every {PULL_INTERVAL_SECONDS}s | feed every {FEED_INTERVAL_SECONDS}s")

    bridge, hasher = load_bridge()
    last_pull = 0

    while True:
        now = time.time()
        if now - last_pull >= PULL_INTERVAL_SECONDS:
            log.info("Pulling new files from droplet...")
            pull_from_droplet()
            last_pull = now

        processed, failed = process_incoming(bridge, hasher)
        if processed or failed:
            log.info(f"Feed cycle: {processed} inserted, {failed} failed")

        time.sleep(FEED_INTERVAL_SECONDS)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        log.exception("Daemon crashed")
        raise
