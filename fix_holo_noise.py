#!/usr/bin/env python3
import re

PATH = "yp_bridge.py"
with open(PATH) as f:
    src = f.read()

# List of all holographic/trinity symbols that are missing from the dylib
HOLO_SYMBOLS = {
    "yp_holo_cascade_new", "yp_holo_cascade_insert_mirror",
    "yp_holo_cascade_apply_gravity", "yp_holo_cascade_auto_tune_all",
    "yp_holo_cascade_query_arrow", "yp_holo_cascade_free",
    "yp_holo_cascade_len", "yp_holo_cascade_vault_count",
    "yp_spectral_holo_new", "yp_spectral_holo_query_direct",
    "yp_spectral_holo_free", "yp_spectral_holo_len",
    "yp_optical_cascade_query_progressive", "yp_optical_cascade_query_full",
    "yp_cymatics_query_meta", "yp_pattern_holo_query",
    "yp_query_auto_with_trinity_hint", "yp_trinity_init",
}

# 1. Comment out dict entries in the FFI available map.
# Use a line-based regex so nested parentheses in argtypes don't break matching.
for sym in HOLO_SYMBOLS:
    pat = rf'^(\s*)("{re.escape(sym)}":\s*\(.*\),\s*)$'
    def repl(m):
        return m.group(1) + f'# [HOLO-MUSEUM] ' + m.group(2)
    src = re.sub(pat, repl, src, flags=re.MULTILINE)

# 2. Comment out wrapper method definitions.
# Pattern: def symbol_name(self, ... until the next method definition at same indentation.
for sym in HOLO_SYMBOLS:
    pat = rf'(    def {re.escape(sym)}\(self.*?\n)(?=    def [a-zA-Z_])'
    def repl(m):
        block = m.group(1)
        lines = block.split('\n')
        commented = []
        for line in lines:
            if line.strip():
                commented.append('# [HOLO-MUSEUM] ' + line)
            else:
                commented.append(line)
        return '\n'.join(commented) + '\n'
    src = re.sub(pat, repl, src, flags=re.DOTALL)

with open(PATH, "w") as f:
    f.write(src)

print(f"Commented out {len(HOLO_SYMBOLS)} holographic/trinity symbols.")
print("Boot should now be clean. No Rust rebuild needed.")
