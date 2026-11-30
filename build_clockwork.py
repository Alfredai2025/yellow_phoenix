#!/usr/bin/env python3
"""
build_clockwork.py — One-command build and verify for the constitutional engine.
"""

import subprocess
import sys
from pathlib import Path

YP_ROOT = Path("/Users/mac/yellow_phoenix")


def run(cmd, cwd=None):
    print(f"$ {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True, cwd=cwd)
    if result.stdout:
        print(result.stdout)
    if result.stderr:
        print(result.stderr, file=sys.stderr)
    return result.returncode == 0


def main():
    print("=" * 60)
    print("YELLOW PHOENIX — CLOCKWORK BUILD & VERIFY")
    print("=" * 60)
    print()

    # 1. Check source files exist
    print("[1] Checking source files...")
    required = [
        YP_ROOT / "src" / "clockwork.rs",
        YP_ROOT / "src" / "clockwork" / "clockwork_debug.rs",
        YP_ROOT / "tests" / "clockwork_debug_test.rs",
    ]
    for f in required:
        if f.exists():
            print(f"    ✅ {f.name}")
        else:
            print(f"    ❌ MISSING: {f}")
            sys.exit(1)
    print()

    # 2. Check lib.rs has clockwork module
    print("[2] Checking lib.rs exports...")
    lib_rs = YP_ROOT / "src" / "lib.rs"
    content = lib_rs.read_text()
    if "pub mod clockwork;" in content:
        print("    ✅ clockwork module exported")
    else:
        print("    ❌ clockwork module NOT in lib.rs")
        sys.exit(1)
    print()

    # 3. Check Cargo.toml has feature
    print("[3] Checking Cargo.toml features...")
    cargo_toml = YP_ROOT / "Cargo.toml"
    cargo_content = cargo_toml.read_text()
    if "clockwork_debug" in cargo_content:
        print("    ✅ clockwork_debug feature declared")
    else:
        print("    ❌ clockwork_debug feature NOT in Cargo.toml")
        sys.exit(1)
    print()

    # 4. Build without debug feature (production)
    print("[4] Building PRODUCTION (no debug)...")
    if not run(["cargo", "build", "--release"], cwd=YP_ROOT):
        print("    ❌ Production build FAILED")
        sys.exit(1)
    print("    ✅ Production build OK")
    print()

    # 5. Build with debug feature
    print("[5] Building with clockwork_debug feature...")
    if not run(
        ["cargo", "build", "--release", "--features", "clockwork_debug"],
        cwd=YP_ROOT,
    ):
        print("    ❌ Debug build FAILED")
        sys.exit(1)
    print("    ✅ Debug build OK")
    print()

    # 6. Run unit tests
    print("[6] Running clockwork unit tests...")
    if not run(["cargo", "test", "--lib", "clockwork", "--", "clockwork"], cwd=YP_ROOT):
        print("    ❌ Unit tests FAILED")
        sys.exit(1)
    print("    ✅ Unit tests passed")
    print()

    # 7. Run debug tests
    print("[7] Running clockwork_debug tests...")
    if not run(
        ["cargo", "test", "--features", "clockwork_debug", "--test", "clockwork_debug_test"],
        cwd=YP_ROOT,
    ):
        print("    ❌ Debug tests FAILED")
        sys.exit(1)
    print("    ✅ Debug tests passed")
    print()

    # 8. Check shared library exists
    print("[8] Checking shared library...")
    lib_paths = [
        YP_ROOT / "target" / "release" / "libpams.dylib",
        YP_ROOT / "target" / "release" / "libpams.so",
    ]
    lib_found = None
    for p in lib_paths:
        if p.exists():
            lib_found = p
            break
    if lib_found:
        size_mb = lib_found.stat().st_size / (1024 * 1024)
        print(f"    ✅ {lib_found.name} ({size_mb:.1f} MB)")
    else:
        print("    ⚠️  Shared library not found (may be static build)")
    print()

    print("=" * 60)
    print("ALL CHECKS PASSED")
    print("=" * 60)
    print()
    print("Next steps:")
    print("    1. Copy clockwork_live.py to your YP directory")
    print("    2. Run: python clockwork_live.py")
    print("    3. For forensic capture:")
    print("       CLOCKWORK_DEBUG_MODE=ALERT python clockwork_live.py")
    print()


if __name__ == "__main__":
    main()
