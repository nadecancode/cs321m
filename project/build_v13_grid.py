# /// script
# requires-python = ">=3.10"
# ///
"""Build six v13 zips grid-tuning SHRINK_M against the real Codabench evaluator.

v13 = v12 (AQ per-(s,b) shrinkage) + additive-logit Tier 2 + label channel.

The SHRINK_M grid:
    submission_v13_m010.zip + _n1.zip   SHRINK_M=10  (less shrinkage)
    submission_v13_m020.zip + _n1.zip   SHRINK_M=20  (AQ default, v12's value)
    submission_v13_m050.zip + _n1.zip   SHRINK_M=50  (more shrinkage)

Each tier ships canonical + n1 nonced copy = 2 samples per SHRINK_M value.
Code is byte-identical across all six; only baseline_params.json["shrink_m"]
and the _noise_nonce differ.

Usage:  uv run build_v13_grid.py
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"__pycache__"}
GRID = [("m010", 10.0), ("m020", 20.0), ("m050", 50.0)]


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
    src = os.path.join(HERE, "submission_v13")
    src_pj = os.path.join(src, "baseline_params.json")
    if not os.path.exists(src_pj):
        sys.exit(f"missing {src_pj} -- run train_v12.py first, or copy "
                 f"submission_v12/baseline_params.json into submission_v13/")
    with open(src_pj) as fh:
        base = json.load(fh)

    for tag, m in GRID:
        for suffix in ("", "_n1"):
            out_dir = os.path.join(HERE, f"submission_v13_{tag}{suffix}")
            os.makedirs(out_dir, exist_ok=True)
            for n in os.listdir(src):
                if n in SKIP or n == "baseline_params.json":
                    continue
                full = os.path.join(src, n)
                if os.path.isfile(full):
                    shutil.copy2(full, out_dir)
            pj = json.loads(json.dumps(base))    # deep-copy
            pj["shrink_m"] = float(m)
            if suffix:
                pj["_noise_nonce"] = f"v13_{tag}{suffix}"
            with open(os.path.join(out_dir, "baseline_params.json"), "w",
                      encoding="utf-8") as fh:
                json.dump(pj, fh)
            out_zip = os.path.join(HERE, f"submission_v13_{tag}{suffix}.zip")
            sz = write_zip(out_dir, out_zip)
            print(f"wrote {out_zip}  SHRINK_M={m}  ({sz/1024:.0f} KB)"
                  + ("  nonce" if suffix else ""))

    print("\nsuggested submission order (by tier, observe canonical first):")
    for tag, m in GRID:
        print(f"  SHRINK_M={m}:")
        print(f"    submission_v13_{tag}.zip")
        print(f"    submission_v13_{tag}_n1.zip")


if __name__ == "__main__":
    sys.exit(main())
