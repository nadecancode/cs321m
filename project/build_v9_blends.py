# /// script
# requires-python = ">=3.10"
# ///
"""Generate the four Codabench-ready zips for the v8/v9 submission grid.

  * submission_v8.zip                    -- v8 standalone (sanity anchor)
  * submission_v9_a03.zip                -- v9 ensemble, alpha=0.3 (v8-heavy)
  * submission_v9_a05.zip                -- v9 ensemble, alpha=0.5 (balanced)
  * submission_v9_a07.zip                -- v9 ensemble, alpha=0.7 (v7-heavy)

Each v9 zip is the same code + the same baseline_params.json, but with the
top-level "v9_alpha" key rewritten. Costs 4 of the 50/day submission budget
to nail the blend; the HANDOFF flags this as the highest-EV use of slots.

Run AFTER `uv run train_v8.py` has written submission_v8/baseline_params.json.

Usage:  uv run build_v9_blends.py
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"__pycache__"}
BLENDS = [("a03", 0.3), ("a05", 0.5), ("a07", 0.7)]


def write_zip(src_dir, out_zip):
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for root, dirs, names in os.walk(src_dir):
            dirs[:] = [d for d in dirs if d not in SKIP]
            for n in sorted(names):
                if n.endswith((".pyc", ".DS_Store")):
                    continue
                full = os.path.join(root, n)
                z.write(full, os.path.relpath(full, src_dir))
    return os.path.getsize(out_zip)


def main():
    v8_dir = os.path.join(HERE, "submission_v8")
    v9_src = os.path.join(HERE, "submission_v9")
    v8_pj = os.path.join(v8_dir, "baseline_params.json")

    if not os.path.exists(v8_pj):
        sys.exit(f"missing {v8_pj} -- run `uv run train_v8.py` first")

    # ---- v8 standalone zip ---- #
    v8_zip = os.path.join(HERE, "submission_v8.zip")
    sz = write_zip(v8_dir, v8_zip)
    print(f"wrote {v8_zip}  ({sz/1024:.0f} KB)")

    # ---- v9 ensembles ---- #
    with open(v8_pj) as fh:
        params = json.load(fh)

    for tag, alpha in BLENDS:
        out_dir = os.path.join(HERE, f"submission_v9_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        # copy code from canonical submission_v9/
        for n in os.listdir(v9_src):
            if n in SKIP or n == "baseline_params.json":
                continue
            shutil.copy2(os.path.join(v9_src, n), os.path.join(out_dir, n))
        # baseline_params.json = v8's params + v9_alpha
        pj = dict(params); pj["v9_alpha"] = float(alpha)
        with open(os.path.join(out_dir, "baseline_params.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(pj, fh)
        out_zip = os.path.join(HERE, f"submission_v9_{tag}.zip")
        sz = write_zip(out_dir, out_zip)
        print(f"wrote {out_zip}  alpha={alpha}  ({sz/1024:.0f} KB)")

    # ---- summary ---- #
    print("\nready to submit:")
    print(f"  {os.path.join(HERE, 'submission_v8.zip'):<60} v8 standalone")
    for tag, alpha in BLENDS:
        print(f"  {os.path.join(HERE, f'submission_v9_{tag}.zip'):<60} "
              f"v9 ensemble alpha={alpha}")


if __name__ == "__main__":
    sys.exit(main())
