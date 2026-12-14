"""scientist_jail.py — Kernel-enforced containment for Yellow's Scientist Sandbox (2026-12-14).

Replaces vocabulary-only safety with real Linux kernel isolation (zero extra packages):
  - `unshare --user --map-root-user --mount --net --pid --fork --mount-proc`
  - Fresh tmpfs `/tmp` (nothing written to host /tmp; vanishes on jail exit).
  - Entire `/root` remounted READ-ONLY inside the namespace — live `src/`, live `target/`,
    `MASTER_OFF`, `.cargo`, `.rustup` cannot be modified even from `unsafe` Rust.
  - Secrets/agent dirs (`/root/.alfred_secrets`, `/root/.ssh`, `/root/.gnupg`, `/root/yp_kimi`,
    `/root/.kimi*`) masked by an empty directory bind-mount — unreadable inside the jail.
  - ONLY `/root/yp_sandbox_cache` (sandbox workdirs + target cache + calibration scratch) is rw.
  - Fresh tmpfs `CARGO_HOME` symlinking the read-only host registry (no host cargo lock writes).
  - Network namespace has ONLY loopback (`Network is unreachable` for any outbound socket).
  - PID namespace sees only its own processes; `prlimit` caps CPU, virtual RAM, file size, procs.
  - Environment scrubbed of any `*KEY*` / `*TOKEN*` / `*SECRET*` / `*PASSWORD*` variables.

Stdlib only. Never touches live `/root/yellow_phoenix/src/` or `target/`.
"""
import os
import subprocess
import tempfile
import time
from pathlib import Path

UNSHARE = "/usr/bin/unshare"
PRLIMIT = "/usr/bin/prlimit"
PYTHON = "/root/yellow_phoenix/.venv/bin/python3"
RW_ROOT = "/root/yp_sandbox_cache"

SECRET_PATHS = (
    "/root/.alfred_secrets", "/root/.ssh", "/root/.gnupg", "/root/yp_kimi",
    "/root/.kimi", "/root/.kimi-code", "/root/.config/gh", "/root/.docker",
)

_JAIL_INIT = r"""
import os, subprocess, sys
rw_root, empty_dir, cargo_home = sys.argv[1], sys.argv[2], sys.argv[3]
cmd = sys.argv[4:]
def run(*a):
    subprocess.run(a, check=True)
run("mount", "--make-rprivate", "/")
run("mount", "-t", "tmpfs", "-o", "size=4G,nosuid,nodev", "tmpfs", "/tmp")
os.makedirs(empty_dir, exist_ok=True)
os.makedirs(cargo_home, exist_ok=True)
# Symlink read-only host cargo registry + bin into tmpfs CARGO_HOME
for item in ("registry", "bin", "env"):
    src = f"/root/.cargo/{item}"
    if os.path.exists(src):
        os.symlink(src, os.path.join(cargo_home, item))
# Remount /root read-only (covers yellow_phoenix src/target/MASTER_OFF, .rustup, etc.)
run("mount", "--bind", "/root", "/root")
run("mount", "-o", "remount,bind,ro", "/root")
# Mask secret & agent-memory directories completely
for sec in __SECRET_PATHS__:
    if os.path.exists(sec):
        run("mount", "--bind", empty_dir, sec)
# Re-open ONLY the sandbox cache/work directory read-write
run("mount", "--bind", rw_root, rw_root)
run("mount", "-o", "remount,bind,rw", rw_root)
os.environ["CARGO_HOME"] = cargo_home
os.environ["HOME"] = cargo_home
os.environ["RUSTUP_HOME"] = "/root/.rustup"
os.execvp("prlimit", ["prlimit", *cmd])
"""


def _scrub_env(env: dict) -> dict:
    bad = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")
    return {k: v for k, v in env.items() if not any(b in k.upper() for b in bad)}


def jailed_run(argv, cwd=None, env=None, cpu_s: int = 900, ram_gb: int = 20,
               fsize_mb: int = 8192, nproc: int = 512, timeout: float = 900.0):
    """Run argv inside the kernel jail. Returns (rc, stdout, stderr, rss_mb).

    rc is None on wall-clock timeout (jail is SIGKILLed).
    """
    Path(RW_ROOT).mkdir(parents=True, exist_ok=True)
    work_tmp = Path(RW_ROOT) / "jail_tmp"
    work_tmp.mkdir(parents=True, exist_ok=True)
    init = _JAIL_INIT.replace("__SECRET_PATHS__", repr(SECRET_PATHS))
    limits = [
        f"--cpu={cpu_s}", f"--as={ram_gb * (1 << 30)}",
        f"--fsize={fsize_mb * (1 << 20)}", "--nofile=1024", f"--nproc={nproc}", "--",
    ]
    full_cmd = [
        UNSHARE, "--user", "--map-root-user", "--mount", "--net", "--pid", "--fork", "--mount-proc",
        PYTHON, "-c", init, RW_ROOT, "/tmp/.empty", "/tmp/cargo_home", *limits, *argv,
    ]
    clean_env = _scrub_env(dict(env or os.environ))
    with tempfile.TemporaryFile(dir=work_tmp) as fo, tempfile.TemporaryFile(dir=work_tmp) as fe:
        proc = subprocess.Popen(full_cmd, cwd=cwd, env=clean_env, stdout=fo, stderr=fe)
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
