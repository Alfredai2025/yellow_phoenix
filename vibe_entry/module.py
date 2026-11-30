"""Crown -> VIBE module (S3). Interface per vibe/algorithms/base/module.py.
Query path: batch-native (crown query mode reads QUERY_IN f32, emits ranked
re-ranked ids). fit(): ONE build config (champion recipe R32/L400/a1.05/p2)
via fit.py (t1_prep + pq_vamana lineage, no rewrites)."""
import os
import subprocess
import tempfile

import numpy as np

from ..base.module import BaseANN

CROWN = os.environ.get("CROWN_BIN", "/opt/crown/crown")
DATA = os.environ.get("YP_DATA_DIR", "/opt/crown/data")


class Crown(BaseANN):
    def __init__(self, metric, R=32, L=400, alpha=1.05, passes=2):
        self.metric = metric  # yahoo-minilm-384-normalized: unit-norm, any metric
        self.build = {"R": R, "L": L, "alpha": alpha, "passes": passes}
        self.ef = 256
        self._batch = None

    def fit(self, X):
        from . import fit as _fit  # package-relative (container sys.path fix, S5 crash #1)
        _fit.build(np.asarray(X, dtype=np.float32), DATA, self.build)

    def set_query_arguments(self, ef):
        self.ef = int(ef)
        self._kill_server()

    # ---- prepared-query hooks (VIBE runner: prepare untimed, run_prepared timed) ----
    def _kill_server(self):
        p = getattr(self, "_proc", None)
        if p is not None and p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=30)
            except Exception:
                p.kill()
        self._proc = None

    def _ensure_server(self, count):
        p = getattr(self, "_proc", None)
        if p is None or p.poll() is not None or getattr(self, "_srv_k", None) != count:
            self._kill_server()
            env = dict(os.environ, YP_DATA_DIR=DATA, EF=str(self.ef),
                       RERANK="1", K_OUT=str(count))
            self._proc = subprocess.Popen([CROWN, "serve"], env=env,
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE)
            self._srv_k = count

    def prepare_query(self, v, count):
        self._ensure_server(count)
        self._pending = np.ascontiguousarray(v, dtype=np.float32)

    def run_prepared_query(self):
        self._proc.stdin.write(self._pending.tobytes())
        self._proc.stdin.flush()
        raw = self._proc.stdout.read(self._srv_k * 4)
        self._presult = np.frombuffer(raw, dtype=np.uint32).astype(np.int64)

    def get_prepared_query_results(self):
        return self._presult

    def _run(self, X, n):
        X = np.ascontiguousarray(X, dtype=np.float32)
        with tempfile.NamedTemporaryFile(suffix=".f32", delete=False) as f:
            X.tofile(f.name)
            qin = f.name
        qout = qin + ".out"
        env = dict(os.environ, YP_DATA_DIR=DATA, EF=str(self.ef),
                   RERANK="1", K_OUT=str(n), QUERY_IN=qin, QUERY_OUT=qout)
        subprocess.run([CROWN, "query"], env=env, check=True, capture_output=True)
        ids = np.fromfile(qout, dtype=np.uint32).reshape(len(X), n).astype(np.int64)
        os.unlink(qin)
        os.unlink(qout)
        return ids

    def query(self, v, n):
        return self._run(np.asarray(v, dtype=np.float32).reshape(1, -1), n)[0]

    def batch_query(self, X, n):
        self._batch = self._run(X, n)

    def get_batch_results(self):
        return self._batch

    def __str__(self):
        b = self.build
        return "Crown(R=%d, L=%d, alpha=%.2f, passes=%d, ef=%d, rerank=f32)" % (
            b["R"], b["L"], b["alpha"], b["passes"], self.ef)
