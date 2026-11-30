"""HolographicMemory — bridge to Rust HolographicCascade for autonomic resonant memory."""

import ctypes
import hashlib
import logging
import os
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger("yp.autonomic.holographic")


class HolographicMemory:
    """Resonant memory using the Rust HolographicCascade.

    Sensor events are hashed to 64-byte patterns and injected into a
    wave-field superposition. Querying returns resonant past events
    by multivector interference, not document retrieval.
    """

    def __init__(self, lib_path: str = None, l1: int = 3, l2: int = 5, l3: int = 7, dim: int = 512):
        self._active = False
        self._ptr = None
        self._lib = None
        self._fallback_events: List[Dict] = []
        self._dim = dim
        self._gravity_buffer: List[bytes] = []
        self._gravity_batch = 32

        try:
            self._lib = self._load_lib(lib_path)
            self._ptr = self._lib.yp_holo_cascade_new(l1, l2, l3, dim)
            if not self._ptr:
                raise RuntimeError("holo_cascade_new returned null")
            self._active = True
            logger.info(f"HolographicMemory active: l1={l1} l2={l2} l3={l3} dim={dim}")
        except Exception as e:
            logger.warning(f"Holographic cascade unavailable ({e}). Running in fallback mode.")
            self._active = False

    def _load_lib(self, lib_path: str = None):
        if lib_path is None:
            base = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            candidates = [
                os.path.join(base, "target", "release", "libpams.dylib"),
                os.path.join(base, "target", "debug", "libpams.dylib"),
                os.path.join(base, "libpams.dylib"),
            ]
            for c in candidates:
                if os.path.exists(c):
                    lib_path = c
                    break
        if not lib_path or not os.path.exists(lib_path):
            raise FileNotFoundError(f"libpams.dylib not found (tried {candidates})")

        lib = ctypes.CDLL(lib_path)

        lib.yp_holo_cascade_new.argtypes = [ctypes.c_size_t] * 4
        lib.yp_holo_cascade_new.restype = ctypes.c_void_p

        lib.yp_holo_cascade_insert_mirror.argtypes = [
            ctypes.c_void_p, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t
        ]
        lib.yp_holo_cascade_insert_mirror.restype = ctypes.c_int32

        lib.yp_holo_cascade_query_arrow.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
            ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_float), ctypes.c_size_t
        ]
        lib.yp_holo_cascade_query_arrow.restype = ctypes.c_size_t

        if hasattr(lib, 'yp_holo_cascade_query_arrow_probes'):
            lib.yp_holo_cascade_query_arrow_probes.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t,
                ctypes.c_size_t, ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                ctypes.c_size_t
            ]
            lib.yp_holo_cascade_query_arrow_probes.restype = ctypes.c_size_t

        lib.yp_holo_cascade_auto_tune_all.argtypes = [ctypes.c_void_p]
        lib.yp_holo_cascade_auto_tune_all.restype = ctypes.c_int32

        lib.yp_holo_cascade_apply_gravity.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint8), ctypes.c_size_t
        ]
        lib.yp_holo_cascade_apply_gravity.restype = ctypes.c_int32

        lib.yp_holo_cascade_free.argtypes = [ctypes.c_void_p]
        lib.yp_holo_cascade_free.restype = None

        lib.yp_holo_cascade_len.argtypes = [ctypes.c_void_p]
        lib.yp_holo_cascade_len.restype = ctypes.c_size_t

        return lib

    @staticmethod
    def _event_to_hash(event: Dict) -> bytes:
        """Deterministic 64-byte SHA-512 from sensor event."""
        text = (
            f"{event.get('sensor', '')}:"
            f"{event.get('severity', '')}:"
            f"{event.get('message', '')}:"
            f"{event.get('category', '')}"
        )
        return hashlib.sha512(text.encode()).digest()

    @staticmethod
    def _event_to_id(event: Dict) -> int:
        """Stable 64-bit ID from event content."""
        text = f"{event.get('sensor', '')}:{event.get('severity', '')}:{event.get('message', '')}"
        return int(hashlib.sha256(text.encode()).hexdigest()[:16], 16)

    def inject(self, event: Dict) -> bool:
        """Inject a sensor event into the holographic field."""
        if not self._active:
            self._fallback_events.append(dict(event))
            return True

        pid = self._event_to_id(event)
        h = self._event_to_hash(event)
        buf = (ctypes.c_uint8 * 64).from_buffer_copy(h)
        rc = self._lib.yp_holo_cascade_insert_mirror(self._ptr, pid, buf, 64)
        ok = (rc == 0)
        if ok:
            self._gravity_buffer.append(h)
            if len(self._gravity_buffer) >= self._gravity_batch:
                self._apply_gravity()
            logger.debug(f"Holo inject: {event.get('sensor')} pid={pid}")
        else:
            logger.warning(f"Holo inject failed: rc={rc}")
        return ok

    def _apply_gravity(self):
        """Apply semantic gravity to re-balance vaults, then auto-tune phases."""
        if not self._active or not self._gravity_buffer:
            return
        try:
            flat = b"".join(self._gravity_buffer)
            buf = (ctypes.c_uint8 * len(flat)).from_buffer_copy(flat)
            n = len(self._gravity_buffer)
            rc = self._lib.yp_holo_cascade_apply_gravity(self._ptr, buf, n)
            if rc == 0:
                self._gravity_buffer.clear()
                self._lib.yp_holo_cascade_auto_tune_all(self._ptr)
            else:
                logger.warning(f"Holo gravity failed: rc={rc}")
        except Exception as e:
            logger.warning(f"Holo gravity error: {e}")

    def query(self, event: Dict, top_k: int = 5) -> List[Tuple[int, float]]:
        """Query resonant past events for a given sensor state."""
        if not self._active:
            # Fallback: simple text similarity over stored events
            return self._fallback_query(event, top_k)

        # Ensure pending gravity is applied before querying
        if self._gravity_buffer:
            self._apply_gravity()

        h = self._event_to_hash(event)
        buf = (ctypes.c_uint8 * 64).from_buffer_copy(h)

        out_ids = (ctypes.c_uint64 * top_k)()
        out_scores = (ctypes.c_float * top_k)()

        n = self._lib.yp_holo_cascade_query_arrow(
            self._ptr, buf, 64, top_k, out_ids, out_scores, top_k
        )

        results = []
        for i in range(n):
            results.append((int(out_ids[i]), float(out_scores[i])))
        return results

    def query_probes(self, event: Dict, top_k: int = 5, n_probes: int = 128) -> List[Tuple[int, float]]:
        """Query with explicit probe count (Option C precision path)."""
        if not self._active:
            return self._fallback_query(event, top_k)

        if self._gravity_buffer:
            self._apply_gravity()

        h = self._event_to_hash(event)
        buf = (ctypes.c_uint8 * 64).from_buffer_copy(h)

        out_ids = (ctypes.c_uint64 * top_k)()
        out_scores = (ctypes.c_float * top_k)()

        if hasattr(self._lib, 'yp_holo_cascade_query_arrow_probes'):
            n = self._lib.yp_holo_cascade_query_arrow_probes(
                self._ptr, buf, 64, top_k, out_ids, out_scores, top_k, n_probes
            )
        else:
            n = self._lib.yp_holo_cascade_query_arrow(
                self._ptr, buf, 64, top_k, out_ids, out_scores, top_k
            )

        results = []
        for i in range(n):
            results.append((int(out_ids[i]), float(out_scores[i])))
        return results

    def _fallback_query(self, event: Dict, top_k: int) -> List[Tuple[int, float]]:
        """Simple fallback when Rust cascade is unavailable."""
        # Return empty — no resonance without the field
        return []

    def auto_tune(self) -> bool:
        """Run phase auto-tuning on the holographic field."""
        if not self._active:
            return False
        rc = self._lib.yp_holo_cascade_auto_tune_all(self._ptr)
        return rc == 0

    def enrich(self, finding: Dict) -> Dict:
        """Add holographic resonance context to a sensor finding."""
        # Inject current event first
        self.inject(finding)

        # Query resonant patterns
        resonant = self.query(finding, top_k=3)

        enriched = dict(finding)
        if resonant:
            enriched["holographic_resonance"] = [
                {"pid": int(pid), "score": round(float(score), 4)}
                for pid, score in resonant
            ]
            enriched["holographic_context"] = (
                f"Resonant with {len(resonant)} past event(s)"
            )
        else:
            enriched["holographic_resonance"] = []
            enriched["holographic_context"] = "No resonance (novel state)"

        enriched["holographic_active"] = self._active
        enriched["holographic_size"] = len(self) if self._active else len(self._fallback_events)
        return enriched

    def __len__(self) -> int:
        if self._active and self._ptr:
            return self._lib.yp_holo_cascade_len(self._ptr)
        return len(self._fallback_events)

    def __del__(self):
        if self._active and self._ptr and self._lib:
            self._lib.yp_holo_cascade_free(self._ptr)
            self._ptr = None
            self._active = False
