# /// script
# requires-python = ">=3.10"
# ///
"""Portable Codabench ZIP builder (no `zip` binary needed).

Usage:  uv run make_zip.py [submission_dir]   (default: submission_v2)
Writes: <dir>.zip  with the directory's contents at the archive root.
"""

import os
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
NAME = sys.argv[1].rstrip("/") if len(sys.argv) > 1 else "submission_v2"
SRC = os.path.join(HERE, NAME)
OUT = os.path.join(HERE, f"{NAME}.zip")
SKIP = {"__pycache__"}

if not os.path.isdir(SRC):
    sys.exit(f"no such submission dir: {SRC}")

with zipfile.ZipFile(OUT, "w", zipfile.ZIP_DEFLATED) as z:
    for root, dirs, names in os.walk(SRC):
        dirs[:] = [d for d in dirs if d not in SKIP]
        for n in sorted(names):
            if n.endswith((".pyc", ".DS_Store")):
                continue
            full = os.path.join(root, n)
            z.write(full, os.path.relpath(full, SRC))

print(f"wrote {OUT} ({os.path.getsize(OUT) / 1024:.0f} KB)")
with zipfile.ZipFile(OUT) as z:
    for i in z.infolist():
        print(f"  {i.file_size:>8d}  {i.filename}")
