"""RustSandboxTestbed — Upgrade 1 (2026-12-14): dry-run Rust compile + A/B benchmark lane.

Mirrors SandboxTestbed's dry-run contract for Yellow's Rust engine, with HARD isolation:
  - Copies ONLY Cargo.toml / Cargo.lock / build.rs / src/ into a fresh tempdir.
  - Uses an ISOLATED CARGO_TARGET_DIR (/root/yp_sandbox_cache/target) so sandbox builds
    can NEVER overwrite /root/yellow_phoenix/target/release/glove_engine.
  - NEVER writes to /root/yellow_phoenix/src/, NEVER promotes, NEVER uploads.
  - Quiet-window law: refuses unless MASTER_OFF exists AND yp-autopoiesis is inactive AND load1 <= 2.0; serialized by flock.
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
import statistics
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
QUIET_LOCK_FILE = REPO_ROOT / "data" / ".quiet_window.lock"
ORGANISM_UNITS = (
    "yp-autopoiesis", "yp-brain", "yp-autofeed", "yp-corpusfp",
    "yp-growth-loop", "yp-diagnosis-loop", "yp-study-loop", "yp-rival-study",
)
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
    def _spawn_rusage(argv, cwd=None, env=None, timeout=60.0):
        """Exact per-child peak RSS via os.wait4 (stdlib; /usr/bin/time not installed)."""
        with tempfile.TemporaryFile() as fo, tempfile.TemporaryFile() as fe:
            proc = subprocess.Popen(argv, cwd=cwd, env=env, stdout=fo, stderr=fe)
            deadline = time.monotonic() + timeout
            ru = None
            while True:
                pid, status, r = os.wait4(proc.pid, os.WNOHANG)
                if pid == proc.pid:
                    ru = r
                    proc.returncode = os.waitstatus_to_exitcode(status)
                    break
                if time.monotonic() > deadline:
                    proc.kill()
                    _, _, ru = os.wait4(proc.pid, 0)
                    proc.returncode = None
                    break
                time.sleep(0.2)
            fo.seek(0); fe.seek(0)
            out = fo.read().decode(errors="replace")
            err = ("TIMEOUT\n" if proc.returncode is None else "") + fe.read().decode(errors="replace")
            rss_mb = round((ru.ru_maxrss if ru else 0) / 1024.0, 1)
            return proc.returncode, out, err, rss_mb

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
        rc, out, err, rss_mb = self._spawn_rusage(
            [str(binary), "bench", str(ef), str(nq), str(passes), str(CALIB_DIR)],
            env=env, timeout=self.bench_timeout)
        qps, recall, fnv = self._parse_bench(out)
        return {"rc": rc, "qps": qps, "recall": recall, "answer_fnv": fnv,
                "rss_mb": rss_mb, "raw_tail": (out + err)[-400:]}

    def organism_states(self) -> Dict[str, str]:
        states = {}
        for u in ORGANISM_UNITS:
            try:
                r = subprocess.run(["systemctl", "is-active", u],
                                   capture_output=True, text=True, timeout=5)
                states[u] = (r.stdout or "").strip() or "unknown"
            except Exception:
                states[u] = "unknown"
        return states

    def wait_for_quiet_window(self, max_wait_s: float = 270.0) -> Dict:
        """Block until MASTER_OFF is set, ALL organism units are fully inactive, and load1 <= max_load.

        'deactivating' is NOT quiet: yp-autopoiesis has TimeoutStopSec=4min and keeps burning CPU
        during SIGTERM shutdown (2026-12-14 lesson). Caller must hold QUIET_LOCK_FILE.
        """
        if not MASTER_OFF.exists():
            # Caller may have just spawned `setsid nohup master_switch.sh off` — allow 20s for touch
            spawn_deadline = time.monotonic() + 20.0
            while not MASTER_OFF.exists() and time.monotonic() < spawn_deadline:
                time.sleep(0.5)
        if not MASTER_OFF.exists():
            return {"ok": False, "stage": "master_switch",
                    "error": "MASTER_OFF absent — pause organism first (master_switch.sh off)"}
        deadline = time.monotonic() + max_wait_s
        while True:
            states = self.organism_states()
            busy = {u: s for u, s in states.items()
                    if s in ("active", "activating", "deactivating", "reloading", "unknown")}
            load1 = os.getloadavg()[0]
            if not busy and load1 <= self.max_load:
                return {"ok": True, "load1": round(load1, 2), "states": states}
            if time.monotonic() >= deadline:
                return {"ok": False, "stage": "quiet_timeout",
                        "error": f"quiet window not reached in {max_wait_s:.0f}s: busy={busy} load1={load1:.2f}"}
            time.sleep(5)

    def run_variant(self, variant_id: str, files: Dict[str, str], ef: int = 5120, nq: int = 200,
                    quiet_wait_s: float = 0.0) -> Dict:
        """Compile + unit-test + A/B benchmark candidate file contents in total isolation."""
        bad = [k for k in files if k not in ALLOWED_FILES]
        if bad:
            return {"status": "refused", "stage": "allowlist", "error": f"files not allowed: {bad}"}
        if not CALIB_DIR.exists():
            return {"status": "refused", "stage": "calibration", "error": f"missing {CALIB_DIR}"}
        if nq < 50:
            return {"status": "failed", "stage": "vacuous_guard", "error": f"nq={nq} < 50 (vacuous pass refused)"}

        LOCK_FILE.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
        qfd = None
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            os.close(fd)
            return {"status": "refused", "stage": "lock", "error": "another rust sandbox run in flight"}

        try:
            qfd = os.open(str(QUIET_LOCK_FILE), os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(qfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return {"status": "refused", "stage": "quiet_lock", "error": "quiet window held by another job"}
            qw = self.wait_for_quiet_window(max_wait_s=quiet_wait_s)
            if not qw.get("ok"):
                return {"status": "refused", "stage": qw.get("stage"), "error": qw.get("error")}

            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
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
                for sub in ("benches", "examples"):
                    if (REPO_ROOT / sub).is_dir():
                        shutil.copytree(REPO_ROOT / sub, sdir_p / sub)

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
                        # P27 rigor (2026-12-14): 3 alternating pairs + median QPS (2-pair noise flips wins)
                        b_runs, n_runs = [], []
                        for _ in range(3):
                            b_runs.append(self._run_calib(BASELINE_BIN, ef, nq))
                            n_runs.append(self._run_calib(new_bin, ef, nq))
                        b_qps_vals = [r["qps"] for r in b_runs if r["qps"]]
                        n_qps_vals = [r["qps"] for r in n_runs if r["qps"]]
                        b_qps = statistics.median(b_qps_vals) if b_qps_vals else 0.0
                        n_qps = statistics.median(n_qps_vals) if n_qps_vals else 0.0
                        b_rec = statistics.median([r["recall"] or 0 for r in b_runs])
                        n_rec = statistics.median([r["recall"] or 0 for r in n_runs])
                        b_rss = min(r["rss_mb"] for r in b_runs)
                        n_rss = min(r["rss_mb"] for r in n_runs)
                        fnv_b = b_runs[-1]["answer_fnv"]
                        fnv_n = n_runs[-1]["answer_fnv"]
                        speedup = (n_qps / b_qps) if b_qps else 0.0
                        ram_ratio = (n_rss / b_rss) if b_rss else 1.0
                        all_rc_ok = all(r["rc"] == 0 for r in b_runs + n_runs)
                        all_fnv_ok = all(r["answer_fnv"] for r in b_runs + n_runs)
                        if not all_rc_ok:
                            verdict = "BENCH-FAILED"  # any arm crashed/timed out on any pass
                        elif len(b_qps_vals) < 3 or len(n_qps_vals) < 3 or not all_fnv_ok:
                            verdict = "TIMING-VOID"  # missing arm / FNV = invalid measurement, never a pass
                        elif n_rec < b_rec - 0.001:
                            verdict = "RECALL-REGRESSION"
                        elif speedup >= 1.03 or (speedup >= 0.98 and ram_ratio <= 0.90):
                            verdict = "PASS"
                        else:
                            verdict = "NO-GAIN"
                        res = {
                            "status": "completed", "verdict": verdict,
                            "ef": ef, "nq": nq, "pairs": 3,
                            "qps_base": round(b_qps, 2), "qps_new": round(n_qps, 2),
                            "qps_base_runs": b_qps_vals, "qps_new_runs": n_qps_vals,
                            "speedup": round(speedup, 4),
                            "recall_base": round(b_rec, 5), "recall_new": round(n_rec, 5),
                            "rss_base_mb": b_rss, "rss_new_mb": n_rss,
                            "fnv_base": fnv_b, "fnv_new": fnv_n,
                            "tie_break_delta": bool(n_rec == b_rec and fnv_b and fnv_n and fnv_b != fnv_n),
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
            if qfd is not None:
                try:
                    fcntl.flock(qfd, fcntl.LOCK_UN)
                except OSError:
                    pass
                os.close(qfd)
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
            os.close(fd)
