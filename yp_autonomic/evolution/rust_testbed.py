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

from yp_autonomic.evolution.scientist_jail import jailed_run, RW_ROOT

REPO_ROOT = Path("/root/yellow_phoenix")
MASTER_OFF = REPO_ROOT / "MASTER_OFF"
CACHE_DIR = Path(RW_ROOT)
WORK_DIR = CACHE_DIR / "work"
SANDBOX_TARGET = CACHE_DIR / "target"
BASELINE_BIN = CACHE_DIR / "baseline_glove_engine"
BASELINE_BUILDER = CACHE_DIR / "baseline_pq_vamana"
BUILD25K_DIR = CACHE_DIR / "build25k"
RESULTS_DIR = REPO_ROOT / "data" / "rust_sandbox" / "results"
LOCK_FILE = REPO_ROOT / "data" / ".rust_sandbox.lock"
QUIET_LOCK_FILE = REPO_ROOT / "data" / ".quiet_window.lock"
ORGANISM_UNITS = (
    "yp-autopoiesis", "yp-brain", "yp-autofeed", "yp-corpusfp",
    "yp-growth-loop", "yp-diagnosis-loop", "yp-study-loop", "yp-rival-study",
)
CALIB_DIR = Path("/root/glove_probe/vibe_data")


def is_allowed_target(rel: str) -> bool:
    """Whole-crate scientist scope (2026-12-14): any live src/**/*.rs file, still tempdir-only."""
    return (isinstance(rel, str) and rel.startswith("src/") and rel.endswith(".rs")
            and ".." not in rel and ".bak" not in rel and "//" not in rel)


ALLOWED_FILES = {str(p.relative_to(REPO_ROOT)) for p in (REPO_ROOT / "src").rglob("*.rs")
                 if is_allowed_target(str(p.relative_to(REPO_ROOT)))}


class RustSandboxTestbed:
    def __init__(self, build_timeout: int = 600, bench_timeout: int = 300, max_load: float = 2.0):
        self.build_timeout = build_timeout
        self.bench_timeout = bench_timeout
        self.max_load = max_load

    @staticmethod
    def _spawn(argv, cwd=None, env=None, timeout=60.0):
        """Run inside the Scientist kernel jail (no net, PID-isolated, /root read-only)."""
        rc, out, err, _ = jailed_run(argv, cwd=cwd, env=env,
                                     cpu_s=int(timeout) + 60, timeout=timeout)
        return rc, out, err

    @staticmethod
    def _spawn_rusage(argv, cwd=None, env=None, timeout=60.0):
        """Jailed execution with exact per-child peak RSS via os.wait4 inside scientist_jail."""
        return jailed_run(argv, cwd=cwd, env=env, cpu_s=int(timeout) + 60, timeout=timeout)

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

    def _run_calib(self, binary: Path, ef: int, nq: int = 200, passes: int = 3,
                   calib_dir: Path = CALIB_DIR, use_coloc: bool = True):
        env = dict(os.environ)
        coloc = calib_dir / "coloc2bit.bin"
        if use_coloc and coloc.exists():
            env["GLOVE_COLOC"] = str(coloc)
            env["GLOVE_HEAP4"] = "1"
        else:
            env.pop("GLOVE_COLOC", None)
        rc, out, err, rss_mb = self._spawn_rusage(
            [str(binary), "bench", str(ef), str(nq), str(passes), str(calib_dir)],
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

    def _bench_pair_median(self, base_bin: Path, new_bin: Path, ef: int, nq: int, pairs: int,
                           calib_dir: Path = CALIB_DIR, use_coloc: bool = True):
        b_runs, n_runs = [], []
        for _ in range(pairs):
            b_runs.append(self._run_calib(base_bin, ef, nq, passes=2, calib_dir=calib_dir, use_coloc=use_coloc))
            n_runs.append(self._run_calib(new_bin, ef, nq, passes=2, calib_dir=calib_dir, use_coloc=use_coloc))
        bq = [r["qps"] for r in b_runs if r["qps"]]
        nq_ = [r["qps"] for r in n_runs if r["qps"]]
        b_qps = statistics.median(bq) if bq else 0.0
        n_qps = statistics.median(nq_) if nq_ else 0.0
        b_rec = statistics.median([r["recall"] or 0 for r in b_runs])
        n_rec = statistics.median([r["recall"] or 0 for r in n_runs])
        # Shared-VM noise guard (2026-12-14 live-fire): identical binaries swung 0.81x..1.39x on
        # ratio-of-medians. Per-pair adjacent ratios cancel slow host-neighbor drift.
        pair_ratios = [n_runs[i]["qps"] / b_runs[i]["qps"]
                       for i in range(min(len(b_runs), len(n_runs)))
                       if b_runs[i]["qps"] and n_runs[i]["qps"] and b_runs[i]["qps"] > 0]
        pair_med = statistics.median(pair_ratios) if pair_ratios else 0.0
        return {
            "ef": ef, "pairs": pairs,
            "qps_base": round(b_qps, 2), "qps_new": round(n_qps, 2),
            "qps_base_runs": bq, "qps_new_runs": nq_,
            "pair_speedups": [round(x, 4) for x in pair_ratios],
            "pair_speedup_median": round(pair_med, 4),
            "speedup": round(n_qps / b_qps, 4) if b_qps else 0.0,
            "recall_base": round(b_rec, 5), "recall_new": round(n_rec, 5),
            "rss_base_mb": min(r["rss_mb"] for r in b_runs),
            "rss_new_mb": min(r["rss_mb"] for r in n_runs),
            "fnv_base": b_runs[-1]["answer_fnv"], "fnv_new": n_runs[-1]["answer_fnv"],
            "rc_ok": all(r["rc"] == 0 for r in b_runs + n_runs),
            "fnv_ok": all(r["answer_fnv"] for r in b_runs + n_runs),
            "len_b": len(bq), "len_n": len(nq_),
        }

    def run_variant(self, variant_id: str, files: Dict[str, str], ef: int = 5120, nq: int = 200,
                    quiet_wait_s: float = 0.0, run_ladder: bool = True) -> Dict:
        """Compile + unit-test + multi-point A/B (primary ef 3 pairs + ef-ladder 2 pairs) in kernel jail."""
        bad = [k for k in files if not is_allowed_target(k)]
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
            WORK_DIR.mkdir(parents=True, exist_ok=True)
            env = self._cargo_env()
            with tempfile.TemporaryDirectory(prefix="yp_rust_sb_", dir=str(WORK_DIR)) as sdir:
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
                        # Primary rung: 3 alternating pairs + median QPS
                        prim = self._bench_pair_median(BASELINE_BIN, new_bin, ef, nq, pairs=3)
                        b_qps, n_qps = prim["qps_base"], prim["qps_new"]
                        b_rec, n_rec = prim["recall_base"], prim["recall_new"]
                        b_rss, n_rss = prim["rss_base_mb"], prim["rss_new_mb"]
                        fnv_b, fnv_n = prim["fnv_base"], prim["fnv_new"]
                        speedup = prim["speedup"]
                        ram_ratio = (n_rss / b_rss) if b_rss else 1.0
                        ladder = [prim]
                        # Scientist matrix: screen walk-heavy (256) and mid (1024) rungs too (2 pairs each)
                        if run_ladder:
                            for rung in (256, 1024, 2048):
                                if rung != ef:
                                    ladder.append(self._bench_pair_median(BASELINE_BIN, new_bin, rung, nq, pairs=2))
                        ladder_recall_drop = any(
                            r["rc_ok"] and (r["recall_new"] < r["recall_base"] - 0.002) for r in ladder)
                        winning_rungs = [
                            r["ef"] for r in ladder
                            if r["rc_ok"] and r["fnv_ok"] and r["len_b"] == r["pairs"] and r["len_n"] == r["pairs"]
                            and r["recall_new"] >= r["recall_base"] - 0.002
                            and r["speedup"] >= 1.04 and r["pair_speedup_median"] >= 1.03
                        ]
                        if not prim["rc_ok"]:
                            verdict = "BENCH-FAILED"
                        elif prim["len_b"] < 3 or prim["len_n"] < 3 or not prim["fnv_ok"]:
                            verdict = "TIMING-VOID"
                        elif n_rec < b_rec - 0.001 and not winning_rungs:
                            verdict = "RECALL-REGRESSION"
                        elif speedup >= 1.03 or (speedup >= 0.98 and ram_ratio <= 0.90) or winning_rungs:
                            verdict = "PASS"
                        else:
                            verdict = "NO-GAIN"
                        res = {
                            "status": "completed", "verdict": verdict,
                            "lane": "query", "ef": ef, "primary_ef": ef,
                            "win_ef": (ef if speedup >= 1.03 else (winning_rungs[0] if winning_rungs else None)),
                            "nq": nq, "pairs": 3,
                            "qps_base": b_qps, "qps_new": n_qps,
                            "qps_base_runs": prim["qps_base_runs"], "qps_new_runs": prim["qps_new_runs"],
                            "speedup": speedup,
                            "recall_base": b_rec, "recall_new": n_rec,
                            "rss_base_mb": b_rss, "rss_new_mb": n_rss,
                            "fnv_base": fnv_b, "fnv_new": fnv_n,
                            "fnv_same": bool(fnv_b and fnv_n and fnv_b == fnv_n),
                            "pair_speedup_median": prim["pair_speedup_median"],
                            "ladder": [{k: r[k] for k in ("ef", "pairs", "qps_base", "qps_new", "speedup", "pair_speedup_median", "recall_base", "recall_new")}
                                       for r in ladder],
                            "ladder_recall_drop": ladder_recall_drop,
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

    # ---------------- Build lane (100k GloVe graph construction) ----------------

    def _ensure_build25k(self):
        """One-time 25k-row GloVe build-lane fixture (payload + fit_prep + queries + exact GT100).
        Sized so L=64 screening builds take ~70s/arm on the flat 2.1GHz VM (100k L=200 took ~15min/arm)."""
        ready = BUILD25K_DIR / ".ready"
        if ready.exists():
            return
        import numpy as np
        BUILD25K_DIR.mkdir(parents=True, exist_ok=True)
        d, n = 200, 25_000
        with open(CALIB_DIR / "payload.f32", "rb") as f:
            payload = np.frombuffer(f.read(n * d * 4), dtype="<f4").reshape(n, d).copy()
        payload.tofile(BUILD25K_DIR / "payload.f32")
        with open(CALIB_DIR / "queries.f32", "rb") as f:
            queries = np.frombuffer(f.read(200 * d * 4), dtype="<f4").reshape(200, d).copy()
        queries.tofile(BUILD25K_DIR / "queries.f32")
        gt = np.empty((200, 100), dtype="<u4")
        for i in range(200):
            dist = ((payload - queries[i]) ** 2).sum(axis=1)
            part = np.argpartition(dist, 100)[:100]
            gt[i] = part[np.argsort(dist[part], kind="stable")].astype("<u4")
        gt.tofile(BUILD25K_DIR / "gt100.u32")
        env = self._cargo_env()
        env["YP_ENCODER"] = "itq"
        fit_prep = "/root/crown_step1/vibe/vibe/algorithms/crown/fit_prep.py"
        rc, out, err = self._spawn(
            ["/root/yellow_phoenix/.venv/bin/python", fit_prep,
             str(BUILD25K_DIR / "payload.f32"), str(BUILD25K_DIR), str(n), str(d)],
            env=env, timeout=600)
        if rc != 0:
            raise RuntimeError(f"build25k fit_prep failed: {(err + out)[-400:]}")
        ready.write_text("ok\n")

    def run_build_variant(self, variant_id: str, files: Dict[str, str], nq: int = 200,
                          quiet_wait_s: float = 0.0) -> Dict:
        """Build-lane A/B: compile pq_vamana, build 25k GloVe graphs (2 alternating pairs),
        measure build wall_s, peak RSS, graph bytes, then query recall/QPS on each built graph.
        Screening recipe ONLY (25k rows, R32/L64/passes=1/h2/ssg=1) — never compared to 1M champion numbers."""
        bad = [k for k in files if not is_allowed_target(k)]
        if bad:
            return {"status": "refused", "stage": "allowlist", "error": f"files not allowed: {bad}"}
        if nq < 50:
            return {"status": "failed", "stage": "vacuous_guard", "error": f"nq={nq} < 50"}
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
            fcntl.flock(qfd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            qw = self.wait_for_quiet_window(max_wait_s=quiet_wait_s)
            if not qw.get("ok"):
                return {"status": "refused", "stage": qw.get("stage"), "error": qw.get("error")}
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            WORK_DIR.mkdir(parents=True, exist_ok=True)
            t0 = time.monotonic()
            self._freeze_baseline()
            if not BASELINE_BUILDER.exists():
                shutil.copy2(REPO_ROOT / "target" / "release" / "pq_vamana", BASELINE_BUILDER)
                BASELINE_BUILDER.chmod(0o755)
            self._ensure_build25k()
            env = self._cargo_env()
            patch_text = ""
            with tempfile.TemporaryDirectory(prefix="yp_rust_build_", dir=str(WORK_DIR)) as sdir:
                sdir_p = Path(sdir)
                for item in ("Cargo.toml", "Cargo.lock", "build.rs"):
                    if (REPO_ROOT / item).exists():
                        shutil.copy2(REPO_ROOT / item, sdir_p / item)
                shutil.copytree(REPO_ROOT / "src", sdir_p / "src",
                                ignore=shutil.ignore_patterns("*.bak*", "*_new.rs", "*_patch.rs"))
                for sub in ("benches", "examples"):
                    if (REPO_ROOT / sub).is_dir():
                        shutil.copytree(REPO_ROOT / sub, sdir_p / sub)
                for rel, new_code in files.items():
                    orig = (REPO_ROOT / rel).read_text(encoding="utf-8")
                    patch_text += "".join(difflib.unified_diff(
                        orig.splitlines(True), new_code.splitlines(True),
                        fromfile=f"a/{rel}", tofile=f"b/{rel}"))
                    (sdir_p / rel).write_text(new_code)
                rc, out, err = self._spawn(["cargo", "test", "--release", "--bin", "pq_vamana"],
                                           cwd=sdir, env=env, timeout=self.build_timeout)
                if rc != 0:
                    res = {"status": "failed", "stage": "cargo_test", "error": (err + out)[-1200:]}
                else:
                    rc, out, err = self._spawn(["cargo", "build", "--release", "--bin", "pq_vamana"],
                                               cwd=sdir, env=env, timeout=self.build_timeout)
                    if rc != 0:
                        res = {"status": "failed", "stage": "cargo_build", "error": (err + out)[-1200:]}
                    else:
                        new_builder = SANDBOX_TARGET / "release" / "pq_vamana"
                        benv = self._cargo_env()
                        benv.update({"YP_R": "32", "YP_L": "64", "YP_ALPHA_MILLI": "1050",
                                     "YP_GF_PASSES": "1", "YP_PRUNE_MODE": "d2", "YP_NBUILD": "25000",
                                     "YP_GF_SELECT": "h2", "YP_GF_SSG": "1", "YP_SEED": "0x5DEECE"})
                        arms = {"base": [], "new": []}
                        with tempfile.TemporaryDirectory(prefix="yp_build25k_runs_", dir=str(WORK_DIR)) as rd:
                            for pair in range(2):
                                for arm, builder in (("base", BASELINE_BUILDER), ("new", new_builder)):
                                    adir = Path(rd) / f"{arm}_{pair}"
                                    shutil.copytree(BUILD25K_DIR, adir)
                                    graph = adir / "graph.ypfl"
                                    bt0 = time.monotonic()
                                    rc, out, err, rss = self._spawn_rusage(
                                        [str(builder), str(adir / "pq_codes.u8"), str(adir / "pq_meta.json"),
                                         str(adir / "payload.f32"), str(graph)],
                                        env=benv, timeout=900)
                                    build_s = round(time.monotonic() - bt0, 2)
                                    if rc != 0 or not graph.exists():
                                        arms[arm].append({"rc": rc or 1, "build_s": build_s, "rss_mb": rss,
                                                          "error": (err + out)[-400:]})
                                        continue
                                    cal = self._run_calib(BASELINE_BIN, 512, nq, passes=2,
                                                          calib_dir=adir, use_coloc=False)
                                    cal.update({"rc": rc if cal["rc"] != 0 else 0, "build_s": build_s,
                                                "build_rss_mb": rss, "graph_bytes": graph.stat().st_size})
                                    arms[arm].append(cal)
                        b, n = arms["base"], arms["new"]
                        if any(x.get("rc") != 0 for x in b + n) or len(b) < 2 or len(n) < 2:
                            verdict = "BENCH-FAILED"
                            res = {"status": "completed", "verdict": verdict, "lane": "build",
                                   "error": (b + n)[0].get("error", "build/bench arm failed"),
                                   "wall_s": round(time.monotonic() - t0, 1)}
                        else:
                            b_s = statistics.median(x["build_s"] for x in b)
                            n_s = statistics.median(x["build_s"] for x in n)
                            b_rec = statistics.median(x["recall"] or 0 for x in b)
                            n_rec = statistics.median(x["recall"] or 0 for x in n)
                            b_qps = statistics.median(x["qps"] or 0 for x in b)
                            n_qps = statistics.median(x["qps"] or 0 for x in n)
                            b_rss = min(x["build_rss_mb"] for x in b)
                            n_rss = min(x["build_rss_mb"] for x in n)
                            b_gb = b[-1]["graph_bytes"]
                            n_gb = n[-1]["graph_bytes"]
                            build_speedup = b_s / n_s if n_s else 0.0
                            rec_ok = n_rec >= b_rec - 0.002
                            if not rec_ok:
                                verdict = "RECALL-REGRESSION"
                            elif (build_speedup >= 1.05 and n_qps >= b_qps * 0.98) or (
                                    n_rec >= b_rec + 0.005 and build_speedup >= 0.95 and n_qps >= b_qps * 1.02):
                                verdict = "PASS"
                            else:
                                verdict = "NO-GAIN"
                            res = {
                                "status": "completed", "verdict": verdict, "lane": "build",
                                "build_base_s": b_s, "build_new_s": n_s, "build_speedup": round(build_speedup, 4),
                                "speedup": round(n_qps / b_qps, 4) if b_qps else 0.0,
                                "qps_base": b_qps, "qps_new": n_qps,
                                "recall_base": round(b_rec, 5), "recall_new": round(n_rec, 5),
                                "rss_base_mb": b_rss, "rss_new_mb": n_rss,
                                "graph_bytes_base": b_gb, "graph_bytes_new": n_gb,
                                "fnv_base": b[-1]["answer_fnv"], "fnv_new": n[-1]["answer_fnv"],
                                "fnv_same": b[-1]["answer_fnv"] == n[-1]["answer_fnv"],
                                "basis": "MEASURED (Xeon Silver 4216 VM / GloVe-200 25k screening build R32/L64/passes=1 / ef=512 / k=100)",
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
