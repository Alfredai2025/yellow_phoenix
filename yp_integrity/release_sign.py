"""release_sign.py — Ed25519-signed release manifest (cryptographic provenance).

RATIONALE (information-budget law — do not re-litigate): embedding a watermark
mark IN the hash or embedding spends information bits, and recall drops — the
bit budget is zero-sum (proven across this project's experiments: every bit
stolen from meaning costs retrieval). So NO watermark bits are embedded in
hashes or embeddings anywhere. Cryptographic provenance gets everything
watermarking promises — any copy of the index can be proven yours — with ZERO
recall cost: an Ed25519-signed release manifest.

Manifest: {version, timestamp, merkle_root, git_commit}. The merkle_root is the
index seal from yp_integrity.seal — so a signed manifest binds a specific,
tamper-evident index build to a signature. The PUBLIC verify key may be
committed; the private key is under Shamir custody (shamir.py), never in git.
"""
import base64
import json
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.serialization import (
    Encoding, PrivateFormat, PublicFormat, NoEncryption)


def _canonical(manifest):
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode()


def generate_keypair():
    """Returns (private_key, public_key_bytes)."""
    priv = Ed25519PrivateKey.generate()
    pub = priv.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
    return priv, pub


def public_key_b64(pub_bytes):
    return base64.b64encode(pub_bytes).decode()


def private_key_bytes(priv):
    return priv.private_bytes(Encoding.Raw, PrivateFormat.Raw, NoEncryption())


def private_from_bytes(b):
    return Ed25519PrivateKey.from_private_bytes(b)


def sign_manifest(priv, version, merkle_root, git_commit, timestamp=None):
    """Sign a release manifest. Returns the manifest dict + base64 signature."""
    manifest = {
        "version": version,
        "timestamp": timestamp if timestamp is not None else time.time(),
        "merkle_root": merkle_root,
        "git_commit": git_commit,
    }
    sig = priv.sign(_canonical(manifest))
    return manifest, base64.b64encode(sig).decode()


def verify_manifest(pub_bytes, manifest, signature_b64):
    """Returns True iff the signature is valid for this exact manifest.

    Any single field tampered (version, timestamp, merkle_root, git_commit)
    breaks the canonical serialization -> verify fails.
    """
    try:
        pub = Ed25519PublicKey.from_public_bytes(pub_bytes)
        sig = base64.b64decode(signature_b64)
        pub.verify(sig, _canonical(manifest))
        return True
    except Exception:
        return False
