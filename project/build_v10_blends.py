# /// script
# requires-python = ">=3.10"
# ///
"""Generate the four Codabench-ready v10 zips.

    submission_v10_g010.zip   z = v7_logit + 0.10 * v8_logit
    submission_v10_g020.zip   z = v7_logit + 0.20 * v8_logit
    submission_v10_g030.zip   z = v7_logit + 0.30 * v8_logit
    submission_v10_g050.zip   z = v7_logit + 0.50 * v8_logit

Each is the same v10 code + v8/v9 baseline_params.json (which already
carries v7's structured params and v8's MLP weights) plus a top-level
"v10_gamma" override.

GAMMA=0 would reproduce v7 (-0.61) exactly; we don't ship that zip
because v7's leaderboard score is the known floor for this family.

Run AFTER `uv run train_v8.py` has populated submission_v8/baseline_params.json.

Usage:  uv run build_v10_blends.py
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"__pycache__"}
BLENDS = [("g010", 0.10), ("g020", 0.20), ("g030", 0.30), ("g050", 0.50)]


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
    v10_src = os.path.join(HERE, "submission_v10")
    v8_pj = os.path.join(HERE, "submission_v8", "baseline_params.json")
    if not os.path.exists(v8_pj):
        sys.exit(f"missing {v8_pj} -- run `uv run train_v8.py` first")
    with open(v8_pj) as fh:
        params = json.load(fh)

    for tag, gamma in BLENDS:
        out_dir = os.path.join(HERE, f"submission_v10_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        # copy code from canonical submission_v10/
        for n in os.listdir(v10_src):
            if n in SKIP or n == "baseline_params.json":
                continue
            shutil.copy2(os.path.join(v10_src, n),
                         os.path.join(out_dir, n))
        # params + per-blend gamma
        pj = dict(params); pj["v10_gamma"] = float(gamma)
        # drop legacy v9_alpha so the file is unambiguous about which blend it serves
        pj.pop("v9_alpha", None)
        with open(os.path.join(out_dir, "baseline_params.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(pj, fh)
        out_zip = os.path.join(HERE, f"submission_v10_{tag}.zip")
        sz = write_zip(out_dir, out_zip)
        print(f"wrote {out_zip}  gamma={gamma}  ({sz/1024:.0f} KB)")

    print("\nready to submit (suggested order):")
    print(f"  {os.path.join(HERE, 'submission_v10_g020.zip'):<60} gamma=0.20  (center)")
    print(f"  {os.path.join(HERE, 'submission_v10_g010.zip'):<60} gamma=0.10  (most-conservative)")
    print(f"  {os.path.join(HERE, 'submission_v10_g030.zip'):<60} gamma=0.30")
    print(f"  {os.path.join(HERE, 'submission_v10_g050.zip'):<60} gamma=0.50  (most-aggressive)")


if __name__ == "__main__":
    sys.exit(main())
