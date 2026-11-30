# ITQ Model Note — Why 512-bit is the correct hash size for Yellow Phoenix

## What happened

The root `~/yellow_phoenix/itq_model_512.npz` was silently overwritten on **Aug 4, 2026** with a 384-bit model (`proj:(384,384)`, `bits:(13166,384)`). The filename said "512" but the math inside was 384. This caused a mismatch:

- `BinaryHNSW` Rust struct: `Hash512 = [u8; 64]` → demands **64 bytes**
- Corrupted model output: 384 bits → **48 bytes**
- Result: `ValueError: hashes must be (N, 64) uint8`

## Why 512-bit is the correct choice

| Reason | Explanation |
|---|---|
| **BinaryHNSW is hardcoded to 64 bytes** | Rust: `pub struct Hash512(pub [u8; 64]);` — no variable size. 512 bits = 64 bytes. |
| **Production mesh is named `mesh_itq_512.bin`** | The static mesh, the `.bin` snapshot, and the FFI all assume 512-bit. |
| **One brain, one language** | Both the mesh query path and BinaryHNSW must speak the same hash space. Mixing 384-bit mesh with 512-bit HNSW = two brains that can't understand each other. |
| **Backup proven correct** | `itq_model_512.backup.1785767150.npz` (Aug 3) outputs true 512 bits. Restoring it fixed everything with zero code changes. |

## The fix (committed Aug 5, 2026)

```bash
cp itq_model_512.backup.1785767150.npz itq_model_512.npz
```

Verified: `ITQHasher().encode("test")` → **512 bits** ✓

## Future guardrails

- The `data/` folder has `itq_model_384.npz` for explicit 384-bit experiments.
- The root `itq_model_512.npz` must **always** be 512-bit. If it drifts to 384 again, BinaryHNSW will crash with the same `64 uint8` error.
- If you ever need 384-bit production, rename the mesh to `mesh_itq_384.bin` and change `Hash512` to `Hash384` in Rust — don't silently overwrite the 512 file.

## Bottom line

Yellow Phoenix is a 512-bit system. The model file, the mesh, and BinaryHNSW all agree on 64-byte hashes. The Aug 4 corruption was an accident; the backup restore returned the system to its designed state.
