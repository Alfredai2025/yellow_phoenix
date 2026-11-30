#!/usr/bin/env python3
"""
autopoiesis_engine.py — Feed droplets into the geometric mesh using existing FFI

Constitutionally aware:
  • Reports health metrics to Golden Hash adjudication
  • Accepts policy (override_level, target_gear) from constitutional tick
  • Local thermal guard overrides constitutional policy
"""

import itertools
import json
import time
from pathlib import Path
from typing import Dict, List, Optional

DROPLET_META = Path("/Users/mac/yellow_phoenix/data/droplets_metadata.jsonl")


class AutopoiesisEngine:
    """
    Ingests droplets into the Rust geometric mesh.
    Wraps the existing yp_unified_mesh_insert_512 FFI function.
    """

    THERMAL_DEFER_C = 70.0
    MEMORY_DEFER_PCT = 95.0

    def __init__(self, bridge, thermal_sensor=None, memory_sensor=None):
        self.bridge = bridge
        self.thermal_sensor = thermal_sensor
        self.memory_sensor = memory_sensor

        # Mesh handle: bridge.mesh_512 (not mesh_512_handle)
        self.mesh = getattr(bridge, 'mesh_512', getattr(bridge, 'mesh_handle', None))
        if self.mesh is None:
            raise RuntimeError("RustBridge has no mesh_512 or mesh_handle attribute")

        # Use bridge wrapper method (3 args: handle, title, hash_hex)
        self.insert_fn = getattr(bridge, 'yp_unified_mesh_insert_512', None)
        if self.insert_fn is None:
            raise RuntimeError("RustBridge has no yp_unified_mesh_insert_512 method")

        # Counters
        self.ingested_count = 0
        self.failed_count = 0
        self._last_ingest_time = 0.0
        self._ingest_timestamps = []
        self._file_offset = 0
        self._batch_size = 100
        self._last_override = None
        self._last_gear = None

    # ------------------------------------------------------------------
    # Local guards
    # ------------------------------------------------------------------
    def _thermal_defer(self) -> bool:
        if self.thermal_sensor:
            try:
                return self.thermal_sensor() > self.THERMAL_DEFER_C
            except Exception:
                pass
        return False

    def _memory_defer(self) -> bool:
        if self.memory_sensor:
            try:
                return self.memory_sensor() > self.MEMORY_DEFER_PCT
            except Exception:
                pass
        return False

    def _should_defer(self) -> bool:
        return self._thermal_defer() or self._memory_defer()

    # ------------------------------------------------------------------
    # Core ingestion
    # ------------------------------------------------------------------
    def _encode(self, text: str) -> Optional[str]:
        """Encode text to 64-byte hash, return as hex string."""
        try:
            hash_bytes = self.bridge.encode_text(text)
            if hash_bytes and len(hash_bytes) == 64:
                return hash_bytes.hex()
        except Exception as e:
            print(f"[Autopoiesis] encode failed: {e}")
        return None

    def ingest(self, title: str, abstract: str) -> int:
        """
        Insert one droplet into the mesh.
        Returns node_id (>=0) on success, -1 on error.
        """
        text = f"{title} {abstract}".strip()
        hash_hex = self._encode(text)
        if not hash_hex:
            self.failed_count += 1
            return -1

        try:
            # Bridge wrapper: (handle, title, hash_hex)
            rc = self.insert_fn(self.mesh, title, hash_hex)
        except Exception as e:
            print(f"[Autopoiesis] insert failed: {e}")
            self.failed_count += 1
            return -1

        if rc >= 0:
            self.ingested_count += 1
            self._ingest_timestamps.append(time.time())
            self._last_ingest_time = time.time()
            return rc
        else:
            self.failed_count += 1
            return -1

    def ingest_batch(self, droplets: List[Dict], batch_size: int = 100) -> Dict:
        results = {"success": 0, "failed": 0, "nodes": []}
        for i, d in enumerate(droplets):
            title = d.get("title", "")
            abstract = d.get("abstract", "")
            if not title:
                continue
            node_id = self.ingest(title, abstract)
            if node_id >= 0:
                results["success"] += 1
                results["nodes"].append(node_id)
            else:
                results["failed"] += 1
            if (i + 1) % batch_size == 0:
                print(f"  [Autopoiesis] Ingested {results['success']}/{i+1}...")
        return results

    def ingest_from_file(self, max_droplets: Optional[int] = None, batch_size: int = 100) -> Dict:
        if not DROPLET_META.exists():
            raise FileNotFoundError(f"Droplet metadata not found: {DROPLET_META}")

        droplets = []
        with open(DROPLET_META) as f:
            for i, line in enumerate(f):
                if max_droplets and i >= max_droplets:
                    break
                try:
                    droplets.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        print(f"[Autopoiesis] Loading {len(droplets)} droplets...")
        start = time.time()
        results = self.ingest_batch(droplets, batch_size=batch_size)
        print(f"[Autopoiesis] Done: {results['success']} ingested, {results['failed']} failed in {time.time()-start:.1f}s")
        return results

    def ingest_next_batch(self, batch_size: int = 100) -> Dict:
        """Ingest the next `batch_size` droplets from the metadata file.

        Resumes from the last file offset and wraps to the beginning at EOF.
        """
        if not DROPLET_META.exists():
            raise FileNotFoundError(f"Droplet metadata not found: {DROPLET_META}")
        if batch_size <= 0:
            return {"success": 0, "failed": 0, "skipped": True, "reason": "zero_batch"}

        droplets = []
        with open(DROPLET_META) as f:
            for line in itertools.islice(f, self._file_offset, self._file_offset + batch_size):
                try:
                    droplets.append(json.loads(line.strip()))
                except json.JSONDecodeError:
                    continue

        if not droplets:
            # Wrap around and try again from the top
            self._file_offset = 0
            with open(DROPLET_META) as f:
                for line in itertools.islice(f, 0, batch_size):
                    try:
                        droplets.append(json.loads(line.strip()))
                    except json.JSONDecodeError:
                        continue

        if not droplets:
            return {"success": 0, "failed": 0, "skipped": True, "reason": "empty_file"}

        results = self.ingest_batch(droplets, batch_size=batch_size)
        self._file_offset += len(droplets)
        results["next_offset"] = self._file_offset
        return results

    # ------------------------------------------------------------------
    # Mesh introspection — per-handle count if available, else global
    # ------------------------------------------------------------------
    def mesh_count(self) -> int:
        """Mesh node count (per-handle if Rust export exists, else global)."""
        # Per-handle count (added for autopoiesis visibility)
        lib = getattr(self.bridge, '_lib', getattr(self.bridge, 'lib', None))
        if lib and hasattr(lib, 'yp_unified_mesh_count'):
            try:
                import ctypes
                func = lib.yp_unified_mesh_count
                func.argtypes = [ctypes.c_void_p]
                func.restype = ctypes.c_int
                return func(self.mesh)
            except Exception:
                pass

        # Global fallback
        try:
            if hasattr(self.bridge, 'yp_mesh_count'):
                return self.bridge.yp_mesh_count()
            elif lib and hasattr(lib, 'yp_mesh_count'):
                import ctypes
                func = lib.yp_mesh_count
                func.restype = ctypes.c_int
                return func()
        except Exception:
            pass
        return -1

    # ------------------------------------------------------------------
    # Constitutional interface: health metrics → Golden Hash
    # ------------------------------------------------------------------
    def get_health_metrics(self) -> Dict:
        elapsed = max(time.time() - self._last_ingest_time, 1.0)
        total = max(self.ingested_count + self.failed_count, 1)
        return {
            "mesh_count": self.mesh_count(),
            "ingested_total": self.ingested_count,
            "failed_total": self.failed_count,
            "failure_rate": round(self.failed_count / total, 4),
            "growth_rate": round(self._recent_growth_rate(), 4),
            "thermal_defer": self._thermal_defer(),
            "memory_defer": self._memory_defer(),
        }

    def compute_score(self) -> float:
        """
        Compute autopoiesis_score (0.1–1.0) for Golden Hash adjudication.
        30% mesh coverage, 40% ingestion health, 30% growth velocity.
        """
        metrics = self.get_health_metrics()
        mesh_count = max(metrics['mesh_count'], 0)
        failure_rate = metrics['failure_rate']
        growth_rate = metrics['growth_rate']

        score = min(1.0, max(0.1,
            0.3 * (mesh_count / 100000) +
            0.4 * (1.0 - failure_rate) +
            0.3 * min(growth_rate / 10.0, 1.0)
        ))
        return round(score, 4)

    def _recent_growth_rate(self, window_seconds=60.0) -> float:
        """Rolling-window growth rate: ingests in last N seconds / N."""
        if not hasattr(self, "_ingest_timestamps"):
            self._ingest_timestamps = []
        now = time.time()
        cutoff = now - window_seconds
        self._ingest_timestamps = [t for t in self._ingest_timestamps if t > cutoff]
        return len(self._ingest_timestamps) / window_seconds

    # ------------------------------------------------------------------
    # Constitutional interface: policy ← Golden Hash
    # ------------------------------------------------------------------
    def set_policy(self, override_level: int, target_gear: int):
        """
        Adjust batch size based on constitutional adjudication.
        Local thermal/memory guards ALWAYS override.
        """
        if self._should_defer():
            self._batch_size = 0
            if self._last_override != "guard":
                print(f"[Autopoiesis] ⏸️  Local guard active: thermal={self._thermal_defer()} mem={self._memory_defer()}")
                self._last_override = "guard"
                self._last_gear = target_gear
            return

        if override_level >= 3:
            self._batch_size = 0
        elif override_level == 2:
            self._batch_size = 5
        elif override_level == 1:
            self._batch_size = 20
        else:
            self._batch_size = 100

        if self._last_override != override_level or self._last_gear != target_gear:
            print(f"[Autopoiesis] Policy applied: override={override_level} gear={target_gear} batch={self._batch_size}")
            self._last_override = override_level
            self._last_gear = target_gear

    @property
    def batch_size(self) -> int:
        return self._batch_size


# =============================================================================
# WIRING
# =============================================================================

def wire_autopoiesis(bridge, thermal_sensor=None, memory_sensor=None):
    """Call once at startup. Returns engine ready to ingest."""
    return AutopoiesisEngine(bridge, thermal_sensor=thermal_sensor, memory_sensor=memory_sensor)


