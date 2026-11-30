# Copyright (C) 2026 Marc John Sawyer
# SPDX-License-Identifier: AGPL-3.0-or-later

import os

YP_ROOT = os.path.expanduser("~/yellow_phoenix")
BRIDGE = os.path.join(YP_ROOT, "yp_bridge.py")

with open(BRIDGE, 'r') as f:
    lines = f.readlines()

# 1. Insert HNSW load after self.use_rust = self.rust.has_mesh
for i, line in enumerate(lines):
    if 'self.use_rust = self.rust.has_mesh' in line:
        insert = [
            '        # v3.6: Load 1M arXiv HNSW if available\n',
            '        self._hnsw_1m_loaded = False\n',
            '        if "phoenix_arxiv_1m" in self.db_path:\n',
            '            hnsw_path = os.path.join(os.path.dirname(self.db_path), "binary_hnsw_arxiv1m_m16.bin")\n',
            '            if os.path.exists(hnsw_path):\n',
            '                try:\n',
            '                    rc = self.rust.binary_hnsw_load(hnsw_path)\n',
            '                    if rc == 0:\n',
            '                        print(f"[HNSW] 1M arXiv index loaded: {hnsw_path}")\n',
            '                        self._hnsw_1m_loaded = True\n',
            '                except AttributeError:\n',
            '                    print(f"[WARN] binary_hnsw_load not available in RustBridge")\n',
        ]
        lines = lines[:i+1] + insert + lines[i+1:]
        break

# 2. Skip ITQ mesh rebuild if HNSW loaded
for i, line in enumerate(lines):
    if 'if not use_saved:' in line and i > 3300:
        lines[i] = line.replace('if not use_saved:', 'if not use_saved and not self._hnsw_1m_loaded:')
        break

# 3. Skip static mesh rebuild in else branch if HNSW loaded
for i, line in enumerate(lines):
    if 'self._rebuild_static_mesh()' in line and i > 3300:
        lines[i] = line.replace(
            'self._rebuild_static_mesh()',
            'self._rebuild_static_mesh() if not self._hnsw_1m_loaded else None'
        )
        break

with open(BRIDGE, 'w') as f:
    f.writelines(lines)

print("Patched yp_bridge.py for 1M HNSW auto-load")
