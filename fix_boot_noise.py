#!/usr/bin/env python3
import re

PATH = "yp_bridge.py"
with open(PATH) as f:
    src = f.read()

# 1. Comment out holographic/trinity/cymatics/optical entries in the FFI available dict
holo_patterns = [
    r'^\s+"yp_pattern_holo_query":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_holo_cascade_query_arrow":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_optical_cascade_query_progressive":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_optical_cascade_query_full":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_spectral_holo_query_direct":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_cymatics_query_meta":\s*\([^)]+,\s*[^)]+\),?\n',
    r'^\s+"yp_query_auto_with_trinity_hint":\s*\([^)]+,\s*[^)]+\),?\n',
]

for pat in holo_patterns:
    src = re.sub(pat, lambda m: "# [HOLO-MUSEUM] " + m.group(0), src, flags=re.M)

# 2. Comment out the wrapper methods (lines ~2503-2677)
wrapper_blocks = [
    ("def yp_pattern_holo_query", "def yp_holo_cascade_query_arrow"),
    ("def yp_holo_cascade_query_arrow", "def yp_optical_cascade_query_progressive"),
    ("def yp_optical_cascade_query_progressive", "def yp_optical_cascade_query_full"),
    ("def yp_optical_cascade_query_full", "def yp_spectral_holo_query_direct"),
    ("def yp_spectral_holo_query_direct", "def yp_cymatics_query_meta"),
    ("def yp_cymatics_query_meta", "def yp_query_auto_with_trinity_hint"),
    ("def yp_query_auto_with_trinity_hint", "def yp_tensor_spectral_512_query"),
]

for start_pat, end_pat in wrapper_blocks:
    pattern = rf'(    {re.escape(start_pat)}.*?)(?=    {re.escape(end_pat)})'
    def repl(m):
        block = m.group(1)
        commented = "\n".join("# [HOLO-MUSEUM] " + line if line.strip() else line for line in block.split("\n"))
        return commented + "\n"
    src = re.sub(pattern, repl, src, flags=re.DOTALL)

# 3. Comment out yp_benchmark_geometric from available dict + wrapper
src = re.sub(r'^\s+"yp_benchmark_geometric":\s*\([^)]+\),\n', lambda m: "# [STUB-MUSEUM] " + m.group(0), src, flags=re.M)

bench_pat = r'(    def yp_benchmark_geometric\(self.*?\n)(?=    def yp_flat_query)'
def bench_repl(m):
    block = m.group(1)
    commented = "\n".join("# [STUB-MUSEUM] " + line if line.strip() else line for line in block.split("\n"))
    return commented + "\n"
src = re.sub(bench_pat, bench_repl, src, flags=re.DOTALL)

with open(PATH, "w") as f:
    f.write(src)

print("Boot noise patch applied. Rebuild not needed (Python only).")
