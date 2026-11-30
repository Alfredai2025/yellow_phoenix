#!/usr/bin/env python3
"""
Build ISM Flat Binary File for Yellow Phoenix
Format: YISM v1 — mmap-friendly, checksum-free (Rust validates on load)

Usage:
    python3 build_ism_flat.py npy --ids doc_ids.npy --hashes hashes_512.npy --output data/ism_1m.bin
    python3 build_ism_flat.py sqlite --db data/papers.db --hash-col yp_hash512 --output data/ism_1m.bin
    python3 build_ism_flat.py verify data/ism_1m.bin
"""
import struct
import os
import argparse
import numpy as np
import sqlite3
from pathlib import Path

ISM_MAGIC = b"YISM"
ISM_VERSION = 1
HASH_BYTES = 64
HEADER_LEN = 4 + 1 + 8 + 1  # magic + version + count + hash_len
RECORD_SIZE = 8 + HASH_BYTES  # doc_id + hash


def build_from_npy(ids_path, hashes_path, out_path: str):
    """Build from NumPy arrays or .npy file paths: ids (uint64) and hashes (uint8, N×64)."""
    ids = np.load(ids_path) if isinstance(ids_path, (str, os.PathLike)) else ids_path
    hashes = np.load(hashes_path) if isinstance(hashes_path, (str, os.PathLike)) else hashes_path

    ids = np.asarray(ids)
    hashes = np.asarray(hashes)

    assert ids.dtype == np.uint64, f"ids must be uint64, got {ids.dtype}"
    assert hashes.dtype == np.uint8, f"hashes must be uint8, got {hashes.dtype}"
    assert hashes.shape[1] == HASH_BYTES, f"hashes must be N×{HASH_BYTES}, got {hashes.shape}"
    assert len(ids) == len(hashes), f"ids ({len(ids)}) != hashes ({len(hashes)})"

    count = len(ids)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, 'wb') as f:
        f.write(ISM_MAGIC)
        f.write(struct.pack('<B', ISM_VERSION))
        f.write(struct.pack('<Q', count))
        f.write(struct.pack('<B', HASH_BYTES))
        for i in range(count):
            f.write(struct.pack('<Q', int(ids[i])))
            f.write(hashes[i].tobytes())

    expected_size = HEADER_LEN + count * RECORD_SIZE
    actual_size = out_path.stat().st_size
    assert actual_size == expected_size, f"Size mismatch: expected {expected_size}, got {actual_size}"

    print(f"[+] Built {out_path}")
    print(f"    Records: {count:,}")
    print(f"    Size: {actual_size / 1e9:.2f} GB")
    print(f"    Record size: {RECORD_SIZE} bytes")


def build_from_sqlite(db_path: str, hash_col: str, out_path: str, id_col: str = "id"):
    """Build from SQLite DB with hex-encoded 512-bit hashes."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    cursor.execute(f"SELECT {id_col}, {hash_col} FROM papers WHERE {hash_col} IS NOT NULL ORDER BY {id_col}")
    rows = cursor.fetchall()
    count = len(rows)
    conn.close()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(out_path, 'wb') as f:
        f.write(ISM_MAGIC)
        f.write(struct.pack('<B', ISM_VERSION))
        f.write(struct.pack('<Q', count))
        f.write(struct.pack('<B', HASH_BYTES))
        for doc_id, hash_hex in rows:
            hash_bytes = bytes.fromhex(hash_hex)
            assert len(hash_bytes) == HASH_BYTES, f"Hash length mismatch for id={doc_id}: {len(hash_bytes)}"
            f.write(struct.pack('<Q', int(doc_id)))
            f.write(hash_bytes)

    expected_size = HEADER_LEN + count * RECORD_SIZE
    actual_size = out_path.stat().st_size
    assert actual_size == expected_size

    print(f"[+] Built {out_path} from {db_path}")
    print(f"    Records: {count:,}")
    print(f"    Size: {actual_size / 1e9:.2f} GB")


def verify(path: str):
    """Verify an ISM flat file header."""
    with open(path, 'rb') as f:
        magic = f.read(4)
        version = struct.unpack('<B', f.read(1))[0]
        count = struct.unpack('<Q', f.read(8))[0]
        hash_len = struct.unpack('<B', f.read(1))[0]

    assert magic == ISM_MAGIC, f"Bad magic: {magic}"
    assert version == ISM_VERSION, f"Bad version: {version}"
    assert hash_len == HASH_BYTES, f"Bad hash_len: {hash_len}"

    actual_size = Path(path).stat().st_size
    expected_size = HEADER_LEN + count * RECORD_SIZE
    assert actual_size == expected_size, f"Size mismatch: expected {expected_size}, got {actual_size}"

    print(f"[✓] {path} valid")
    print(f"    Records: {count:,}")
    print(f"    Size: {actual_size / 1e9:.2f} GB")
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build ISM Flat binary files")
    sub = parser.add_subparsers(dest="cmd")

    p_npy = sub.add_parser("npy", help="Build from NumPy arrays")
    p_npy.add_argument("--ids", required=True)
    p_npy.add_argument("--hashes", required=True)
    p_npy.add_argument("--output", required=True)

    p_sql = sub.add_parser("sqlite", help="Build from SQLite")
    p_sql.add_argument("--db", required=True)
    p_sql.add_argument("--hash-col", default="yp_hash512")
    p_sql.add_argument("--id-col", default="id")
    p_sql.add_argument("--output", required=True)

    p_ver = sub.add_parser("verify", help="Verify an ISM file")
    p_ver.add_argument("path")

    args = parser.parse_args()

    if args.cmd == "npy":
        build_from_npy(args.ids, args.hashes, args.output)
    elif args.cmd == "sqlite":
        build_from_sqlite(args.db, args.hash_col, args.output, args.id_col)
    elif args.cmd == "verify":
        verify(args.path)
    else:
        parser.print_help()
