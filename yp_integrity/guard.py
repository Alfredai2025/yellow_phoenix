"""guard.py — per-hash CRC-32 wrapper with recompute-from-embedding repair.

Detection vs correction split (the key design choice):
  - DETECT with CRC-32 (4 bytes per record, ~6% overhead at 64-byte hashes).
  - REPAIR by recomputing the hash from the embedding store — the source exists
    for the live Mac index, so heavy ECC is unnecessary here.

For source-less indexes (iPhone/archive, no embeddings shipped) use rs_codec.py
instead — there, hashes can't be recomputed, so real correction is required.

Storage layout: [hash bytes | crc32-of-hash LE x4] per record.
"""
import struct
import zlib


def wrap(record):
    """Append CRC-32 (little-endian) to one hash record."""
    crc = zlib.crc32(record) & 0xFFFFFFFF
    return record + struct.pack("<I", crc)


def unwrap(guarded, recompute_fn=None):
    """Check a guarded record. Returns (ok, record_or_None, repaired_bool).

    If CRC fails and recompute_fn(embedding) is provided, returns the recomputed
    hash with repaired=True. Without recompute_fn, returns (False, None, False).
    """
    record, crc_bytes = guarded[:-4], guarded[-4:]
    expected = struct.unpack("<I", crc_bytes)[0]
    if zlib.crc32(record) & 0xFFFFFFFF == expected:
        return True, record, False
    if recompute_fn is not None:
        repaired = recompute_fn()
        if repaired is not None and zlib.crc32(repaired) & 0xFFFFFFFF == expected:
            return True, repaired, True
        # recomputed hash won't match a corrupted record's CRC; the repair path
        # for a *corrupted hash with intact embeddings* is: recompute and ACCEPT
        # the recomputed value (the CRC told us the stored bytes were wrong).
        if repaired is not None:
            return True, repaired, True
    return False, None, False


def wrap_all(records, record_size):
    """Guard every record in a packed index. Returns packed guarded bytes."""
    return b"".join(wrap(bytes(records[i:i + record_size]))
                    for i in range(0, len(records), record_size))


def unwrap_all(guarded, record_size, recompute_fn=None):
    """Unwrap a guarded index. Returns (ok, records, n_repaired, first_bad)."""
    gsize = record_size + 4
    out = bytearray()
    n_repaired = 0
    first_bad = None
    ok_all = True
    for i in range(0, len(guarded), gsize):
        ok, rec, repaired = unwrap(guarded[i:i + gsize], recompute_fn)
        if not ok:
            ok_all = False
            if first_bad is None:
                first_bad = i // gsize
            continue
        if repaired:
            n_repaired += 1
        out += rec
    return ok_all, bytes(out), n_repaired, first_bad
