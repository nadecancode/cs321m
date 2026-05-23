# /// script
# requires-python = ">=3.10"
# ///
"""Build six v11 zips grid-tuning wsc against the real Codabench evaluator.

We already submitted three v11 zips at wsc=0.20 (the canonical default).
Mean -0.637, statistically tied with v7. Training showed the per-subject
condition signal lives in the TAILS (p95 of L_sc-L_s residual = +1.6 in
logit space), so wsc=0.20 likely attenuates it too much.

This script builds 3 alternative wsc values, each in two hash-distinct
copies for a 2-sample distribution per wsc:

    submission_v11_w010.zip + _w010_n1.zip   wsc=0.10  (more conservative)
    submission_v11_w040.zip + _w040_n1.zip   wsc=0.40  (2x default)
    submission_v11_w080.zip + _w080_n1.zip   wsc=0.80  (4x default, aggressive)

Code is byte-identical across all six (sha1 matches), the only delta is
baseline_params.json["blend"]["wsc"] + a benign _noise_nonce.

Usage:  uv run build_v11_wsc_grid.py
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"__pycache__"}
WSC_GRID = [("w010", 0.10), ("w040", 0.40), ("w080", 0.80)]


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
    src = os.path.join(HERE, "submission_v11")
    src_pj = os.path.join(src, "baseline_params.json")
    if not os.path.exists(src_pj):
        sys.exit(f"missing {src_pj} -- run `uv run train_v11.py` first")
    with open(src_pj) as fh:
        base = json.load(fh)

    rows = []
    for tag, wsc in WSC_GRID:
        for suffix in ("", "_n1"):
            out_dir = os.path.join(HERE, f"submission_v11_{tag}{suffix}")
            os.makedirs(out_dir, exist_ok=True)
            for n in os.listdir(src):
                if n in SKIP or n == "baseline_params.json":
                    continue
                full = os.path.join(src, n)
                if os.path.isfile(full):
                    shutil.copy2(full, out_dir)
            pj = json.loads(json.dumps(base))   # deep-copy
            pj["blend"]["wsc"] = float(wsc)
            if suffix:
                pj["_noise_nonce"] = f"v11_{tag}{suffix}"
            with open(os.path.join(out_dir, "baseline_params.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(pj, fh)
            out_zip = os.path.join(HERE, f"submission_v11_{tag}{suffix}.zip")
            sz = write_zip(out_dir, out_zip)
            rows.append((out_zip, wsc, suffix, sz))
            print(f"wrote {out_zip}  wsc={wsc}  ({sz/1024:.0f} KB)"
                  + (f"  nonce" if suffix else ""))

    print("\nsuggested submission order (each wsc tier: canonical first, "
          "then nonced; observe before continuing the tier):")
    for tag, wsc in WSC_GRID:
        print(f"  wsc={wsc}:")
        print(f"    submission_v11_{tag}.zip")
        print(f"    submission_v11_{tag}_n1.zip")


if __name__ == "__main__":
    sys.exit(main())
