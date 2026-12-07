# Key Custody Record — YP Integrity Layer

**Scheme:** Shamir secret sharing over GF(256), (K=3, N=5) — any 3 of 5 shares
reconstruct; 2 or fewer reveal nothing (information-theoretic). Implementation:
`yp_integrity/shamir.py` (tests: `tests/test_provenance.py`).

## What is under custody

1. **Release-signing private key** (Ed25519, 32 bytes; public key in
   `yp_integrity/PUBLIC_KEY.b64`). Signs release manifests
   (`yp_integrity/release_sign.py`). Never in git.
2. **Constitution genesis seed** (`YP_COMMUNITY_BUILD`) — the first real custody
   operation per the build order.

## Share locations (decided 2026-09-26; contents NEVER committed)

| Share | Location | Medium |
|---|---|---|
| release_key 1/5 | `~/.yp_custody/release_key_share_1_of_5.json` | this Mac, user home (outside repo) |
| release_key 2/5 | `~/.yp_custody/release_key_share_2_of_5.json` | this Mac, user home |
| release_key 3/5 | `~/.yp_custody/release_key_share_3_of_5.json` | this Mac, user home |
| release_key 4/5 | `~/.yp_custody/release_key_share_4_of_5.json` | PENDING off-machine copy (external drive) |
| release_key 5/5 | `~/.yp_custody/release_key_share_5_of_5.json` | PENDING off-machine copy (printed paper) |
| genesis_seed 1–3 | `~/.yp_custody/genesis_seed_share_*_of_5.json` | this Mac (demonstration custody) |
| genesis_seed 4–5 | `~/.yp_custody/genesis_seed_share_{4,5}_of_5.json` | PENDING off-machine copies |

## Outstanding physical actions (require a human, not code)

- Copy shares 4/5 (both sets) to an external drive and a printed paper record,
  stored separately from the Mac. Until then, all 5 shares live on one disk,
  which defeats the purpose — treat the off-machine copies as the gating step
  before any real release is signed.

## Verification record

- 2026-09-26: release key reconstructed from shares 1,3,5 — matches (fingerprint
  sha256(priv)[:16] = `f2cd6bf792e4f955`, recorded in the session report).
- 2026-09-26: genesis seed reconstructed from shares 1,2,3 — matches.
