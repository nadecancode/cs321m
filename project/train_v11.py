# /// script
# requires-python = ">=3.10"
# dependencies = ["pyarrow","huggingface_hub","pyyaml"]
# ///
"""Train v11 = v7 + subject x condition interaction.

v7 already has:
    L_global, L_subject, L_benchmark, L_benchmark,cond, L_subject,benchmark
    plus the hashed-ngram item-easiness ridge.

What v7 is still blind to: how much a given subject benefits (or suffers)
from a given test condition.  L_benchmark,cond captures the average
condition effect on a benchmark across all subjects; this doesn't.

v11 adds a structured table:

    L_subject,cond = logit( shrink( k_sc, n_sc,
                                    sigmoid(L_subject),
                                    K_SUBJ_COND ) )

and a blend term:

    z += wsc * (L_subject,cond - L_subject)

This is the "(subject, condition) residual deviation from this subject's
mean ability."  Strong shrinkage (K_SUBJ_COND=10) toward L_subject means a
thin (sid, cond) cell contributes ~0 effect -- cold-start safe.

Reuses v7's item-easiness ridge + all structured tables verbatim. The new
table is the only thing trained here. CPU-only, ~5 min wallclock; the slow
step is streaming responses from HF parquet.

Usage:  uv run train_v11.py
"""
import json
import math
import os
import re
import sys

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"

K_SUBJ_COND = 10.0          # matches K_BENCH_COND
MIN_SUPPORT = 3
WSC_DEFAULT = 0.20          # matches wbc=0.20 (similar shape of residual)

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")


def nrm(s):
    return "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def nrm_cond(s):
    t = nrm(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def shrink(k, n, parent_p, kappa):
    return (k + kappa * parent_p) / (n + kappa)


def main():
    # ---- start from v7's params (reuse all structured tables + ridge) ---- #
    v7_path = os.path.join(HERE, "submission_v7", "baseline_params.json")
    if not os.path.exists(v7_path):
        sys.exit(f"missing {v7_path} -- run `uv run train_v7.py` first")
    with open(v7_path) as fh:
        P = json.load(fh)
    Lmu = float(P["logit_global"])
    SUBJ = P["subject_logit"]

    # ---- dataset registry ---- #
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(
        open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    print(f"[v11] audited benchmarks: {len(audited)}")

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

    # ---- stream responses, accumulate (sid, cond) counts ---- #
    subj_cond = {}   # "sid||cond" -> [n, k]
    cond_counts = {} # cond -> n   (diagnostic: how often each condition appears)
    g = [0, 0]
    cols = ["subject_id", "test_condition", "response"]
    for bid in audited:
        thr = bmeta.get(bid, {"thr": 0.5})["thr"]
        pf = pq.ParquetFile(
            hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        rows = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, cc, rr in zip(d["subject_id"], d["test_condition"],
                                   d["response"]):
                try:
                    v = float(rr)
                except (TypeError, ValueError):
                    continue
                if v != v or sid is None:
                    continue
                y = 1 if v >= thr else 0
                ck = nrm_cond(cc)
                key = sid + "||" + ck
                a = subj_cond.get(key)
                if a is None:
                    subj_cond[key] = [1, y]
                else:
                    a[0] += 1
                    a[1] += y
                cond_counts[ck] = cond_counts.get(ck, 0) + 1
                g[0] += 1
                g[1] += y
                rows += 1
        print(f"[v11]   {bid:<18}  responses={rows:>9d}  "
              f"cells_so_far={len(subj_cond):>6d}")

    # ---- shrink toward subject's prior ---- #
    subject_cond_logit = {}
    n_kept = 0
    n_dropped = 0
    deltas = []          # diagnostic: (L_sc - L_s)
    for sc, (n, k) in subj_cond.items():
        if n < MIN_SUPPORT:
            n_dropped += 1
            continue
        sid = sc.split("||", 1)[0]
        Ls = SUBJ.get(sid, Lmu)
        parent_p = sigmoid(Ls)
        Lsc = logit(shrink(k, n, parent_p, K_SUBJ_COND))
        subject_cond_logit[sc] = Lsc
        deltas.append(Lsc - Ls)
        n_kept += 1

    if deltas:
        deltas.sort()
        med = deltas[len(deltas) // 2]
        p05 = deltas[max(0, int(len(deltas) * 0.05))]
        p95 = deltas[min(len(deltas) - 1, int(len(deltas) * 0.95))]
        print(f"[v11] L_sc - L_s residuals: median={med:+.3f}  "
              f"p05={p05:+.3f}  p95={p95:+.3f}  (zero would mean cond has no "
              f"per-subject effect)")

    print(f"[v11] (sid, cond) cells: total={len(subj_cond)}  "
          f"kept(n>={MIN_SUPPORT})={n_kept}  dropped={n_dropped}")
    cond_summary = sorted(cond_counts.items(), key=lambda kv: -kv[1])[:10]
    print(f"[v11] top conditions: {cond_summary}")
    print(f"[v11] total responses scanned: {g[0]:,}  "
          f"global pass-rate: {(g[1]+1)/(g[0]+2):.4f}")

    # ---- write v11 params (v7 + new table + new blend weight) ---- #
    out = dict(P)
    out.pop("_display_sorted", None)
    out["subject_cond_logit"] = subject_cond_logit
    blend = dict(P.get("blend", {}))
    # carry over v7 defaults; only set keys that weren't present
    blend.setdefault("ws", 0.85)
    blend.setdefault("wi", 0.50)
    blend.setdefault("wb", 0.12)
    blend.setdefault("wbc", 0.20)
    blend.setdefault("wsb", 0.30)
    blend["wsc"] = WSC_DEFAULT
    out["blend"] = blend
    out["_v11_meta"] = {
        "K_subj_cond": K_SUBJ_COND,
        "min_support": MIN_SUPPORT,
        "n_subj_cond_cells_kept": n_kept,
        "wsc_default": WSC_DEFAULT,
    }

    op_dir = os.path.join(HERE, "submission_v11")
    op = os.path.join(op_dir, "baseline_params.json")
    os.makedirs(op_dir, exist_ok=True)
    with open(op, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"[v11] wrote {op} ({os.path.getsize(op)//1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
