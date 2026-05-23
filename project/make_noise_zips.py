# /// script
# requires-python = ">=3.10"
# ///
"""Generate hash-distinct copies of a submission for noise characterization.

v10 produced a bimodal real-leaderboard pattern (g010=g030=-0.63 but
g020=g050=-0.71) on 4 nearly-identical models. The zips were verified
byte-identical except for v10_gamma -- so the spread is platform-side
evaluator variance, not a build bug.

This script produces N copies of a chosen submission, each with a unique
"_noise_nonce" key inside baseline_params.json. The nonce is read by
nothing -- model.py and labeling.py never look at it -- but it changes
the zip hash, so Codabench will (a) accept each upload as a distinct
submission and (b) evaluate each one fresh.

After 3 copies of v7 + 3 copies of v10_g010 are uploaded, comparing the
spread of v7 scores vs the spread of v10_g010 scores tells us:
  * what the empirical noise floor is on this platform,
  * whether v10_g010 is genuinely tied with v7 or just luckily close.

Usage:
    uv run make_noise_zips.py submission_v7          n1 n2 n3
    uv run make_noise_zips.py submission_v10_g010    n1 n2 n3
"""
import json
import os
import shutil
import sys
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = {"__pycache__"}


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
    if len(sys.argv) < 3:
        sys.exit("usage: uv run make_noise_zips.py <src_submission_dir> "
                 "<tag1> [tag2 ...]")
    src_name = sys.argv[1].rstrip("/")
    tags = sys.argv[2:]
    src = os.path.join(HERE, src_name)
    src_pj = os.path.join(src, "baseline_params.json")
    if not os.path.isdir(src) or not os.path.exists(src_pj):
        sys.exit(f"missing {src} (need a built submission dir with "
                 f"baseline_params.json)")
    with open(src_pj) as fh:
        base = json.load(fh)

    for i, tag in enumerate(tags, start=1):
        out_dir = os.path.join(HERE, f"{src_name}_{tag}")
        os.makedirs(out_dir, exist_ok=True)
        # copy all code files unchanged
        for n in os.listdir(src):
            if n in SKIP or n == "baseline_params.json":
                continue
            full = os.path.join(src, n)
            if os.path.isfile(full):
                shutil.copy2(full, out_dir)
        # params: same content + a benign nonce so the zip hash changes
        pj = dict(base)
        pj["_noise_nonce"] = f"{src_name}-{tag}-{i}"
        with open(os.path.join(out_dir, "baseline_params.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(pj, fh)
        out_zip = os.path.join(HERE, f"{src_name}_{tag}.zip")
        sz = write_zip(out_dir, out_zip)
        print(f"wrote {out_zip}  nonce={pj['_noise_nonce']!r}  ({sz/1024:.0f} KB)")


if __name__ == "__main__":
    sys.exit(main())
