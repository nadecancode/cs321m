# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow", "pyyaml"]
# ///
"""Offline trainer for the Predictive Evaluation Competition baseline.

Downloads the *audited* (public) response tables from
``aims-foundations/measurement-db``, fits the empirical-Bayes shrunken
additive-logit parameters, and writes ``submission/baseline_params.json``.

Runs on CPU in a few minutes, uses no GPU and zero Modal credit. Memory is
bounded: parquet is streamed in record batches and only small aggregate
counters (per subject / benchmark / condition / interaction) are kept.

Usage:  uv run train_baseline.py
"""

import ast
import json
import os
import re
import sys

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

REPO = "aims-foundations/measurement-db"
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "submission_v4", "baseline_params.json")

# Shrinkage strengths (pseudo-counts toward the parent estimate).
K_SUBJECT = 15.0
K_BENCH = 15.0
K_BENCH_COND = 10.0
K_INTER = 25.0
K_DOMAIN = 15.0
K_SD_INTER = 40.0          # subject x domain: heavier shrink (degrades to v1)
K_SC_INTER = 40.0          # subject x condition
INTER_MIN_SUPPORT = 5
SD_MIN_SUPPORT = 20
EPSILON = 0.01

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def norm(s):
    if s is None:
        return ""
    return _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_cond(s):
    t = norm(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def logit(p):
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    import math
    return math.log(p / (1.0 - p))


def sigmoid(z):
    import math
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def shrink(k, n, parent_p, kappa):
    """Empirical-Bayes posterior mean: pull the cell rate toward parent_p."""
    return (k + kappa * parent_p) / (n + kappa)


def main():
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))

    manifest = yaml.safe_load(
        open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(
        d for d, m in manifest["datasets"].items()
        if m.get("status") == "audited" and f"{d}.parquet" in files)
    print(f"[train] audited benchmarks with response files: {len(audited)}")
    print("        " + ", ".join(audited))

    # ---- benchmark registry: names + binarization rule ------------------- #
    bpath = hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")
    bench_meta = {}
    for r in pq.read_table(bpath).to_pylist():
        bid = r["benchmark_id"]
        scale_nums = [float(x) for x in _NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (scale_nums and max(scale_nums) <= 1.0)
                  or not scale_nums)
        thr = 0.5 if binary else (min(scale_nums) + max(scale_nums)) / 2.0
        rd = r.get("domain")
        if isinstance(rd, (list, tuple)):
            doms = list(rd)
        else:
            try:
                doms = list(ast.literal_eval(str(rd))) if rd and str(rd).startswith("[") else []
            except (ValueError, SyntaxError):
                doms = []
        bench_meta[bid] = {"name": r.get("name") or bid, "thr": thr,
                           "dom": norm(doms[0]) if doms else "none"}

    def to_label(bid, raw):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        if v != v:  # NaN
            return None
        return 1 if v >= bench_meta.get(bid, {"thr": 0.5})["thr"] else 0

    # ---- subject registry: alias map + display names --------------------- #
    spath = hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")
    subj_alias = {}        # normalized string -> subject_id
    subj_display = {}      # subject_id -> normalized display name (>=4 chars)
    for r in pq.read_table(spath).to_pylist():
        sid = r["subject_id"]
        cands = [r.get("display_name"), r.get("hub_repo")]
        try:
            cands += list(ast.literal_eval(r.get("raw_labels_seen") or "[]"))
        except (ValueError, SyntaxError):
            pass
        hub = r.get("hub_repo")
        if hub and "/" in str(hub):
            cands.append(str(hub).split("/")[-1])
        for c in cands:
            n = norm(c)
            if len(n) >= 3:
                subj_alias.setdefault(n, sid)
        dn = norm(r.get("display_name"))
        if len(dn) >= 4:
            subj_display[sid] = dn

    # ---- stream responses, accumulate counts ----------------------------- #
    g = [0, 0]                                  # [n, k]
    subj, bench, bcond, inter = {}, {}, {}, {}  # key -> [n, k]
    dom, sdom, scond = {}, {}, {}               # v4: domain / s x dom / s x cond
    cols = ["subject_id", "benchmark_id", "test_condition", "response"]

    for bid in audited:
        path = hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset")
        pf = pq.ParquetFile(path)
        rows = 0
        for batch in pf.iter_batches(batch_size=65536, columns=cols):
            d = batch.to_pydict()
            for sid, bb, cc, rr in zip(d["subject_id"], d["benchmark_id"],
                                       d["test_condition"], d["response"]):
                y = to_label(bid, rr)
                if y is None:
                    continue
                bkey = bb or bid
                ck = norm_cond(cc)
                dk = bench_meta.get(bid, {}).get("dom", "none")
                g[0] += 1
                g[1] += y
                for tbl, key in ((subj, sid), (bench, bkey),
                                 (bcond, bkey + "||" + ck),
                                 (inter, sid + "||" + bkey),
                                 (dom, dk),
                                 (sdom, sid + "||" + dk),
                                 (scond, sid + "||" + ck)):
                    c = tbl.get(key)
                    if c is None:
                        tbl[key] = [1, y]
                    else:
                        c[0] += 1
                        c[1] += y
                rows += 1
        print(f"[train]   {bid:<16} responses={rows:,}")

    n_all, k_all = g
    p_g = (k_all + 1.0) / (n_all + 2.0)
    L_mu = logit(p_g)
    print(f"[train] total responses={n_all:,}  global pass-rate={p_g:.4f}")

    subject_logit = {s: logit(shrink(k, n, p_g, K_SUBJECT))
                     for s, (n, k) in subj.items()}
    benchmark_logit = {b: logit(shrink(k, n, p_g, K_BENCH))
                       for b, (n, k) in bench.items()}

    benchmark_cond_logit = {}
    for bc, (n, k) in bcond.items():
        b = bc.split("||", 1)[0]
        parent_p = sigmoid(benchmark_logit.get(b, L_mu))
        benchmark_cond_logit[bc] = logit(shrink(k, n, parent_p, K_BENCH_COND))

    subject_benchmark_inter = {}
    for sb, (n, k) in inter.items():
        if n < INTER_MIN_SUPPORT:
            continue
        s, b = sb.split("||", 1)
        expected = (subject_logit.get(s, L_mu)
                    + (benchmark_logit.get(b, L_mu) - L_mu))
        p_sb = shrink(k, n, sigmoid(expected), K_INTER)
        subject_benchmark_inter[sb] = logit(p_sb) - expected

    # v4: domain main + subject x domain + subject x condition residuals
    domain_logit = {dk: logit(shrink(k, n, p_g, K_DOMAIN))
                    for dk, (n, k) in dom.items()}
    subject_domain_inter = {}
    for sd, (n, k) in sdom.items():
        if n < SD_MIN_SUPPORT:
            continue
        s, dk = sd.split("||", 1)
        expected = (subject_logit.get(s, L_mu)
                    + (domain_logit.get(dk, L_mu) - L_mu))
        subject_domain_inter[sd] = logit(shrink(k, n, sigmoid(expected),
                                                K_SD_INTER)) - expected
    subject_cond_inter = {}
    for sc, (n, k) in scond.items():
        if n < SD_MIN_SUPPORT:
            continue
        s = sc.split("||", 1)[0]
        expected = subject_logit.get(s, L_mu)
        subject_cond_inter[sc] = logit(shrink(k, n, sigmoid(expected),
                                              K_SC_INTER)) - expected

    benchmark_alias = {}
    benchmark_domain = {}
    for bid in audited:
        dk = bench_meta.get(bid, {}).get("dom", "none")
        for key in (norm(bid), norm(bench_meta.get(bid, {}).get("name", bid))):
            benchmark_alias[key] = bid
            benchmark_domain[bid] = dk

    params = {
        "version": "baseline-v4",
        "epsilon": EPSILON,
        "logit_global": L_mu,
        "subject_logit": subject_logit,
        "benchmark_logit": benchmark_logit,
        "benchmark_cond_logit": benchmark_cond_logit,
        "subject_benchmark_inter": subject_benchmark_inter,
        "domain_logit": domain_logit,
        "subject_domain_inter": subject_domain_inter,
        "subject_cond_inter": subject_cond_inter,
        "benchmark_domain": benchmark_domain,
        "subject_alias": subj_alias,
        "subject_display": subj_display,
        "benchmark_alias": benchmark_alias,
        "_meta": {
            "audited_benchmarks": audited,
            "n_responses": n_all,
            "n_subjects": len(subject_logit),
            "n_bench_cond": len(benchmark_cond_logit),
            "n_interactions": len(subject_benchmark_inter),
            "shrinkage": {"subject": K_SUBJECT, "benchmark": K_BENCH,
                          "bench_cond": K_BENCH_COND, "interaction": K_INTER},
        },
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(params, fh)
    kb = os.path.getsize(OUT) / 1024.0
    print(f"[train] wrote {OUT}  ({kb:.0f} KB)")
    print(f"[train] subjects={len(subject_logit)} benchmarks={len(benchmark_logit)} "
          f"bench_cond={len(benchmark_cond_logit)} interactions="
          f"{len(subject_benchmark_inter)} aliases={len(subj_alias)}")


if __name__ == "__main__":
    sys.exit(main())
