# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow","huggingface_hub","pyyaml"]
# ///
"""Train v12 = port of austinqho/cs321m's per-(subject,benchmark) shrinkage.

The method (from github.com/austinqho/cs321m, ablations/per_subject_
benchmark_perbench_shrink/):

    For (subject s, benchmark b) with n observations and k hits:

        prior = bench_rate[b]                 # benchmark's OWN mean
        p     = (k + SHRINK_M * prior)        # SHRINK_M = 20.0
              / (n + SHRINK_M)

    3-tier fallback:
        Tier 1: exact (s, b) cell
        Tier 2: per-subject totals shrunk toward bench_rate[b]
        Tier 3: bench_rate[b] (or base_rate if benchmark unknown)

Why this might beat v7: v7 shrinks subject ability and benchmark difficulty
SEPARATELY toward GLOBAL pass-rate, then adds in logit space. The
subject_benchmark interaction in v7 shrinks the RESIDUAL toward zero
(prior = additive prediction). v12 instead shrinks each (s, b) pair
DIRECTLY toward THAT BENCHMARK'S mean -- the right prior for extreme
benchmarks (cybench ~8%, androidworld ~88%) where the global prior
(~0.67) is structurally wrong.

This is the same family v1 / v7 / v11 belong to (structured EB-Rasch),
but with a different shrinkage geometry. CPU-only, ~5 min. Reuses v7's
subject_alias / benchmark_alias / subject_display for robust matching of
free-form subject_content / benchmark strings at inference.

Usage:  uv run train_v12.py
"""
import json
import os
import re
import sys

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"

SHRINK_M = 20.0                # AQ's default
EPS = 0.001                    # log-loss clip (mirrors AQ's CLIP_LO / 1-CLIP_HI)

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")


def nrm(s):
    return "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def main():
    # ---- reuse v7's subject/benchmark aliases for free-form string matching --- #
    v7_path = os.path.join(HERE, "submission_v7", "baseline_params.json")
    if not os.path.exists(v7_path):
        sys.exit(f"missing {v7_path} -- run `uv run train_v7.py` first")
    with open(v7_path) as fh:
        v7 = json.load(fh)
    subject_alias = v7["subject_alias"]
    subject_display = v7["subject_display"]
    benchmark_alias = v7["benchmark_alias"]

    # ---- dataset registry ---- #
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(
        open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    print(f"[v12] audited benchmarks: {len(audited)}")

    bmeta = {}
    for r in pq.read_table(
            hf_hub_download(REPO, "benchmarks.parquet",
                            repo_type="dataset")).to_pylist():
        nums = [float(x) for x in _NUM.findall(
            str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        bmeta[r["benchmark_id"]] = {
            "thr": 0.5 if binary else (min(nums) + max(nums)) / 2.0,
        }

    # ---- stream responses, accumulate per-pair and per-benchmark stats ---- #
    # pair_key = subject_id + "|||" + benchmark_id
    pairs = {}            # pair_key -> [n, hits]
    bench_n = {}          # benchmark_id -> n
    bench_hits = {}       # benchmark_id -> hits
    g_n = 0
    g_hits = 0
    cols = ["subject_id", "benchmark_id", "response"]
    SEP = "|||"

    for bid in audited:
        thr = bmeta.get(bid, {"thr": 0.5})["thr"]
        pf = pq.ParquetFile(
            hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        rows = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, rr in zip(d["subject_id"], d["benchmark_id"],
                                   d["response"]):
                try:
                    v = float(rr)
                except (TypeError, ValueError):
                    continue
                if v != v or sid is None:
                    continue
                y = 1 if v >= thr else 0
                bkey = bb or bid
                key = sid + SEP + bkey
                a = pairs.get(key)
                if a is None:
                    pairs[key] = [1, y]
                else:
                    a[0] += 1
                    a[1] += y
                bench_n[bkey] = bench_n.get(bkey, 0) + 1
                bench_hits[bkey] = bench_hits.get(bkey, 0) + y
                g_n += 1
                g_hits += y
                rows += 1
        print(f"[v12]   {bid:<18}  responses={rows:>9d}  "
              f"pairs={len(pairs):>6d}")

    base_rate = (g_hits + 1.0) / (g_n + 2.0)
    bench_rate = {b: bench_hits[b] / bench_n[b] for b in bench_n}

    print(f"[v12] total responses: {g_n:,}  global pass-rate: {base_rate:.4f}")
    rs = sorted(bench_rate.items(), key=lambda kv: kv[1])
    print(f"[v12] benchmark rates:")
    for b, r in rs:
        print(f"  {b:<18}  rate={r:.3f}  n={bench_n[b]:>8d}")

    # ---- write v12 params ---- #
    out = {
        "version": "v12-aq-per-benchmark-shrinkage",
        "shrink_m": SHRINK_M,
        "base_rate": float(base_rate),
        "bench_rate": {b: float(r) for b, r in bench_rate.items()},
        "pairs": {k: {"n": int(n), "hits": int(h)}
                  for k, (n, h) in pairs.items()},
        # aliases for robust subject_content / benchmark matching at inference
        "subject_alias": subject_alias,
        "subject_display": subject_display,
        "benchmark_alias": benchmark_alias,
        "epsilon": EPS,
        "_v12_meta": {
            "shrink_m": SHRINK_M,
            "n_pairs": len(pairs),
            "n_responses": g_n,
            "source": "github.com/austinqho/cs321m ablations/"
                      "per_subject_benchmark_perbench_shrink",
        },
    }

    op_dir = os.path.join(HERE, "submission_v12")
    op = os.path.join(op_dir, "baseline_params.json")
    os.makedirs(op_dir, exist_ok=True)
    with open(op, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"[v12] wrote {op} ({os.path.getsize(op)//1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
