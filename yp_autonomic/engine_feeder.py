"""
Engine Feeder — Python bridge to Rust engine_feeder FFI.
Submits new paper embeddings to the mesh growth queue.
"""

import ctypes
import json
import logging
import time
from pathlib import Path
from typing import Iterable, Optional, Union

import numpy as np

logger = logging.getLogger("yp.autonomic.engine_feeder")

BASE_DIR = Path(__file__).parent.parent
STATE_PATH = BASE_DIR / "data" / "growth_state.json"


class EngineFeeder:
    """Python wrapper around Rust engine_feeder FFI."""

    def __init__(self, lib_path: Optional[str] = None, capacity: int = 1024):
        self._ptr = None
        self._lib = None

        if lib_path is None:
            candidates = [
                BASE_DIR / "target" / "release" / "libpams.dylib",
                BASE_DIR / "target" / "debug" / "libpams.dylib",
                BASE_DIR / "libpams.dylib",
            ]
            for c in candidates:
                if c.exists():
                    lib_path = str(c)
                    break

        if not lib_path or not Path(lib_path).exists():
            raise FileNotFoundError(f"libpams.dylib not found")

        self._lib = ctypes.CDLL(lib_path)

        self._lib.engine_feeder_new.argtypes = [ctypes.c_size_t]
        self._lib.engine_feeder_new.restype = ctypes.c_void_p

        self._lib.engine_feeder_drop.argtypes = [ctypes.c_void_p]
        self._lib.engine_feeder_drop.restype = None

        self._lib.engine_feeder_submit.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_size_t,
            ctypes.c_uint64,
        ]
        self._lib.engine_feeder_submit.restype = ctypes.c_int32

        self._ptr = self._lib.engine_feeder_new(capacity)
        if not self._ptr:
            raise RuntimeError("engine_feeder_new returned null")

        # Default to paused until an explicit resume signal is present.
        self.paused = True
        if STATE_PATH.exists():
            try:
                with open(STATE_PATH) as f:
                    data = json.load(f)
                self.paused = data.get("paused", True)
            except Exception:
                pass

        logger.info(f"EngineFeeder ready, paused={self.paused}")

    def submit(
        self,
        paper_id: Union[int, str],
        embedding: Union[np.ndarray, Iterable[float]],
    ) -> bool:
        """Submit a paper embedding to the feeder queue.

        Args:
            paper_id: stable numeric/paper id.
            embedding: 1-D float vector (will be cast to float32).
        """
        if self.paused or not self._ptr:
            return False

        arr = np.asarray(embedding, dtype=np.float32)
        if arr.ndim != 1:
            raise ValueError("embedding must be 1-D")

        vec_bytes = arr.tobytes()
        pid = int(paper_id) if isinstance(paper_id, (int, str)) else 0

        rc = self._lib.engine_feeder_submit(
            self._ptr,
            vec_bytes,
            len(vec_bytes),
            ctypes.c_uint64(pid),
        )
        return rc == 0

    def pause(self):
        """Pause auto-ingest and persist state."""
        self.paused = True
        self._save_state()
        logger.info("EngineFeeder paused")

    def unpause(self):
        """Resume auto-ingest and persist state."""
        self.paused = False
        self._save_state()
        logger.info("EngineFeeder unpaused")

    def _save_state(self):
        try:
            data = {}
            if STATE_PATH.exists():
                with open(STATE_PATH) as f:
                    data = json.load(f)
            data["paused"] = self.paused
            data["updated_at"] = time.time()
            STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
            with open(STATE_PATH, "w") as f:
                json.dump(data, f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to save growth state: {e}")

    def __del__(self):
        if self._ptr and self._lib:
            self._lib.engine_feeder_drop(self._ptr)
            self._ptr = None


if __name__ == "__main__":
    f = EngineFeeder()
    print(f"EngineFeeder: paused={f.paused}")
