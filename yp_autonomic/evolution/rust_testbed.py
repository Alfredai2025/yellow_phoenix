"""RustSandboxTestbed — Upgrade 1 (2026-12-14): dry-run Rust compile + A/B benchmark lane.

Mirrors SandboxTestbed's dry-run contract for Yellow's Rust engine, with HARD isolation:
  - Copies ONLY Cargo.toml / Cargo.lock / build.rs / src/ into a fresh tempdir.
  - Uses an ISOLATED CARGO_TARGET_DIR (/root/yp_sandbox_cache/target) so sandbox builds
    can NEVER overwrite /root/yellow_phoenix/target/release/glove_engine.
  - NEVER writes to /root/yellow_phoenix/src/, NEVER promotes, NEVER uploads.
  - Quiet-window law: refuses if MASTER_OFF exists or load1 > 2.0; serialized by flock.
  - Offline build (CARGO_NET_OFFLINE=true) using the host's existing cargo cache.
"""
import difflib
import fcntl
import glob
import json
import os
import re
import resource
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Dict

REPO_ROOT = Path("/root/yellow_phoenix")
MASTER_OFF = REPO_ROOT / "MASTER_OFF"
CACHE_DIR = Path("/root/yp_sandbox_cache")
SANDBOX_TARGET = CACHE_DIR / "target"
BASELINE_BIN = CACHE_DIR / "baseline_glove_engine"
RESULTS_DIR = REPO_ROOT / "data" / "rust_sandbox" / "results"
LOCK_FILE = REPO_ROOT / "data" / ".rust_sandbox.lock"
CALIB_DIR = Path("/root/glove_probe/vibe_data")
ALLOWED_FILES = {"src/glove2_kernel.rs", "src/bin/glove_engine.rs"}


class RustSandboxTestbed:
    def __init__(self, build_timeout: int = 600, bench_timeout: int = 300, max_load: float = 2.0):
        self.build_timeout = build_timeout
        self.bench_timeout = bench_timeout
        self.max_load = max_load

    @staticmethod
    def _spawn(argv, cwd=None, env=None, timeout=60.0):
        proc = subprocess.Popen(argv, cwd=cwd, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            out, err = proc.communicate(timeout=timeout)
            return proc.returncode, out.decode(errors="replace"), err.decode(errors="replace")
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.communicate()
            return None, "", "TIMEOUT"

    @staticmethod
    def _parse_bench(out: str):
        qps = recall = None
        for m in re.finditer(r"STEADY ef=\d+: qps=([\d.]+).*?R@100=([\d.]+)", out):
            qps, recall = float(m.group(1)), float(m.group(2))
        fnv = re.findall(r"answer-fnv=([0-9a-f]+)", out)
        return qps, recall, (fnv[-1] if fnv else None)

    def _freeze_baseline(self):
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        if not BASELINE_BIN.exists():
            shutil.copy2(REPO_ROOT / "target" / "release" / "glove_engine", BASELINE_BIN)
            BASELINE_BIN.chmod(0o755)

    def _cargo_env(self):
        env = dict(os.environ)
        env["PATH"] = "/root/.cargo/bin:" + env.get("PATH", "")
        env["CARGO_TARGET_DIR"] = str(SANDBOX_TARGET)
        env["CARGO_NET_OFFLINE"] = "true"
        env["CARGO_INCREMENTAL"] = "0"
        return env

    def _run_calib(self, binary: Path, ef: int, nq: int = 200, passes: int = 3):
        env = dict(os.environ)
        coloc = CALIB_DIR / "coloc2bit.bin"
        if coloc.exists():
            env["GLOVE_COLOC"] = str(coloc)
            env["GLOVE_HEAP4"] = "1"
        else:
            env.pop("GLOVE_COLOC", None)
        rss0 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        rc, out, err = self._spawn([str(binary), "bench", str(ef), str(nq), str(passes), str(CALIB_DIR)],
                                   env=env, timeout=self.bench_timeout)
        rss1 = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
        qps, recall, fnv = self._parse_bench(out)
        return {"rc": rc, "qps": qps, "recall": recall, "answer_fnv": fnv,
                "rss_mb": round(max(rss0, rss1) / 1024.0, 1), "raw_tail": (out + err)[-400:]}

    def run_variant(self, variant_id: str, files: Dict[str, str], ef: int = 5120, nq: int = 200) -> Dict:
        """Compile + unit-test + A/B benchmark candidate file contents in total isolation."""
        if MASTER_OFF.exists():
            return {"status": "refused", "stage": "master_off", "error": "MASTER_OFF present"}
        load1 = os.getloadavg()[0]
        if load1 > self.max_load:
            return {"status": "refused", "stage": "load", "error": f"load1={load1:.2f} > {self.max_load}"}
        bad = [k for k in files if k not in ALLOWED_FILES]
        if bad:
            return {"status": "refused", "stage": "allowlist", "error": f"files not allowed: {bad}"}
        if not CALIB_DIR.exists():
            return {"status": "refused", "stage": "calibration", "error": f"missing {CALIB_DIR}"}

        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return {"status": "refused", "stage": "lock", "error": "another rust sandbox run in flight"}

        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        try:
            self._freeze_baseline()
            SANDBOX_TARGET.mkdir(parents=True, exist_ok=True)
            env = self._cargo_env()
            with tempfile.TemporaryDirectory(prefix="yp_rust_sb_") as sdir:
                sdir_p = Path(sdir)
                for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
                    if (REPO_ROOT / item).exists():
                        shutil.copy2(REPO_ROOT / item, sdir_p / item)
                shutil.copytree(REPO_ROOT / "src", sdir_p / "src",
                                ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))

                patch_text = ""
                for rel, new_code in files.items():
                    orig = (REPO_ROOT / rel).read_text(encoding="utf-8")
                    patch_text += "".join(difflib.unified_diff(
                        orig.splitlines(True), new_code.splitlines(True),
                        fromfile=f"a/{rel}", tofile=f"b/{rel}"))
                    (sdir_p / rel).write_text(new_code)

                rc, out, err = self._spawn(["cargo", "test", "--release", "--bin", "glove_engine"],
                                           cwd=sdir, env=env, timeout=self.build_timeout)
                if rc != 0:
                    res = {"status": "failed", "stage": "cargo_test", "rc": rc,
                           "error": (err + out)[-1200:], "wall_s": round(time.monotonic() - t0, 1)}
                else:
                    rc, out, err = self._spawn(["cargo", "build", "--release", "--bin", "glove_engine"],
                                               cwd=sdir, env=env, timeout=self.build_timeout)
                    if rc != 0:
                        res = {"status": "failed", "stage": "cargo_build", "rc": rc,
                               "error": (err + out)[-1200:], "wall_s": round(time.monotonic() - t0, 1)}
                    else:
                        new_bin = SANDBOX_TARGET / "release" / "glove_engine"
                        # Alternating baseline / candidate pairs (warm pass 1 excluded in bench)
                        b_runs, n_runs = [], []
                        for _ in range(2):
                            b_runs.append(self._run_calib(BASELINE_BIN, ef, nq))
                            n_runs.append(self._run_calib(new_bin, ef, nq))
                        b_qps = sum(r["qps"] for r in b_runs if r["qps"]) / max(1, len([r for r in b_runs if r["qps"]]))
                        n_qps = sum(r["qps"] for r in n_runs if r["qps"]) / max(1, len([r for r in n_runs if r["qps"]]))
                        b_rec = max(r["recall"] or 0 for r in b_runs)
                        n_rec = max(r["recall"] or 0 for r in n_runs)
                        b_rss = min(r["rss_mb"] for r in b_runs)
                        n_rss = min(r["rss_mb"] for r in n_runs)
                        speedup = (n_qps / b_qps) if b_qps else 0.0
                        ram_ratio = (n_rss / b_rss) if b_rss else 1.0
                        if not n_qps or not n_rec:
                            verdict = "BENCH-FAILED"
                        elif n_rec < b_rec - 0.001:
                            verdict = "RECALL-REGRESSION"
                        elif speedup >= 1.03 or (speedup >= 0.98 and ram_ratio <= 0.90):
                            verdict = "PASS"
                        else:
                            verdict = "NO-GAIN"
                        res = {
                            "status": "completed", "verdict": verdict,
                            "ef": ef, "nq": nq,
                            "qps_base": round(b_qps, 2), "qps_new": round(n_qps, 2),
                            "speedup": round(speedup, 4),
                            "recall_base": b_rec, "recall_new": n_rec,
                            "rss_base_mb": b_rss, "rss_new_mb": n_rss,
                            "fnv_base": b_runs[-1]["answer_fnv"], "fnv_new": n_runs[-1]["answer_fnv"],
                            "wall_s": round(time.monotonic() - t0, 1),
                        }
            patch_path = RESULTS_DIR / f"{variant_id}.patch"
            patch_path.write_text(patch_text)
            res["patch_path"] = str(patch_path)
            res["variant_id"] = variant_id
            res["ts"] = time.strftime("%Y-%m-%dT%H:%M:%S")
            (RESULTS_DIR / f"{variant_id}.json").write_text(json.dumps(res, indent=1))
            return res
        finally:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
