# /// script
# requires-python = ">=3.10"
# dependencies = ["huggingface_hub", "pyarrow", "pyyaml"]
# ///
"""Offline, honest validation of the baseline under the competition's regime.

The competition is *item cold-start*: every scored item is unseen, subjects are
all seen. We reproduce that here by splitting on a hash of ``item_id`` — the
held-out items never appear in fitting — then:

  1. re-fit the baseline params on the TRAIN items only (independent
     reimplementation of the train_baseline.py math, so a bug in one is
     unlikely to hide in the other);
  2. render the four input fields the way the platform would, including the
     adaptive-label channel (K labels/benchmark chosen by labeling.py);
  3. score on held-out items with the competition's primary metric, mean
     log-likelihood (higher is better), plus AUC;
  4. compare against the two reference baselines the starter kit ships
     (global majority-rate and per-subject-mean accuracy) computed from the
     TRAIN split only, so the comparison is fair.

Usage:  uv run smoke_test.py
"""

import ast
import hashlib
import importlib.util
import math
import os
import random
import sys

import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

REPO = "aims-foundations/measurement-db"
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "submission")

HOLDOUT_FRAC = 0.20
PER_BENCH_CAP = 4000          # cap eval rows per benchmark for speed
K_PER_BENCH = 5               # adaptive labels revealed per benchmark
SEED = 7

# Same shrinkage constants as train_baseline.py.
K_SUBJECT, K_BENCH, K_BC, K_INTER, INTER_MIN = 15.0, 15.0, 10.0, 25.0, 5
import re
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")


def norm(s):
    return "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def ncond(s):
    t = norm(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def logit(p):
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def sig(z):
    return 1 / (1 + math.exp(-z)) if z >= 0 else math.exp(z) / (1 + math.exp(z))


def shrink(k, n, parent, kap):
    return (k + kap * parent) / (n + kap)


def is_holdout(item_id):
    h = int(hashlib.md5(str(item_id).encode()).hexdigest(), 16)
    return (h % 100) < int(HOLDOUT_FRAC * 100)


def load_submission():
    """Import the real model.py / labeling.py from submission/."""
    sys.path.insert(0, SUB)
    import featurelib  # noqa: F401  (ensures local module resolves)
    spec_m = importlib.util.spec_from_file_location("model", os.path.join(SUB, "model.py"))
    spec_l = importlib.util.spec_from_file_location("labeling", os.path.join(SUB, "labeling.py"))
    m = importlib.util.module_from_spec(spec_m)
    spec_m.loader.exec_module(m)
    l = importlib.util.module_from_spec(spec_l)
    spec_l.loader.exec_module(l)
    return m, l


def main():
    random.seed(SEED)
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    manifest = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, mm in manifest["datasets"].items()
                     if mm.get("status") == "audited" and f"{d}.parquet" in files)

    # registries
    bmeta = {}
    for r in pq.read_table(hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")).to_pylist():
        nums = [float(x) for x in _NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        bmeta[r["benchmark_id"]] = {
            "name": r.get("name") or r["benchmark_id"],
            "thr": 0.5 if binary else (min(nums) + max(nums)) / 2.0}

    subj_desc, subj_alias, subj_disp = {}, {}, {}
    for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist():
        sid = r["subject_id"]
        dn = r.get("display_name") or sid
        parts = [dn]
        if r.get("provider") and str(r["provider"]) != "None":
            parts.append(f"by {r['provider']}")
        if r.get("params") and str(r["params"]) != "None":
            parts.append(f"{r['params']} parameters")
        if r.get("release_date") and str(r["release_date"]) != "None":
            parts.append(f"released {r['release_date']}")
        subj_desc[sid] = ", ".join(parts)
        cands = [dn, r.get("hub_repo")]
        try:
            cands += list(ast.literal_eval(r.get("raw_labels_seen") or "[]"))
        except (ValueError, SyntaxError):
            pass
        for c in cands:
            if len(norm(c)) >= 3:
                subj_alias.setdefault(norm(c), sid)
        if len(norm(dn)) >= 4:
            subj_disp[sid] = norm(dn)

    items = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            items[iid] = c

    def to_y(bid, raw):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        return None if v != v else (1 if v >= bmeta.get(bid, {"thr": .5})["thr"] else 0)

    # ---- stream: fit aggregates on TRAIN items, collect EVAL rows -------- #
    g = [0, 0]
    subj, bench, bc, inter = {}, {}, {}, {}
    subj_tr = {}                      # per-subject train counts (reference)
    eval_rows = []                    # (sid, bkey, cond, y, item_content, bench_name)
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]

    for bid in audited:
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        ev = 0
        for batch in pf.iter_batches(batch_size=65536, columns=cols):
            d = batch.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"], d["item_id"]):
                y = to_y(bid, rr)
                if y is None:
                    continue
                bkey = bb or bid
                ck = ncond(cc)
                if is_holdout(iid):
                    if ev < PER_BENCH_CAP and random.random() < 0.5:
                        eval_rows.append((sid, bkey, ck, y,
                                          items.get(iid) or f"{bid} item",
                                          bmeta.get(bid, {}).get("name", bid)))
                        ev += 1
                    continue
                g[0] += 1; g[1] += y
                sc = subj_tr.get(sid)
                subj_tr[sid] = [1, y] if sc is None else [sc[0] + 1, sc[1] + y]
                for tbl, key in ((subj, sid), (bench, bkey),
                                 (bc, bkey + "||" + ck), (inter, sid + "||" + bkey)):
                    c = tbl.get(key)
                    if c is None:
                        tbl[key] = [1, y]
                    else:
                        c[0] += 1; c[1] += y

    n_all, k_all = g
    p_g = (k_all + 1) / (n_all + 2)
    L_mu = logit(p_g)
    s_log = {s: logit(shrink(k, n, p_g, K_SUBJECT)) for s, (n, k) in subj.items()}
    b_log = {b: logit(shrink(k, n, p_g, K_BENCH)) for b, (n, k) in bench.items()}
    bc_log = {}
    for key, (n, k) in bc.items():
        pp = sig(b_log.get(key.split("||", 1)[0], L_mu))
        bc_log[key] = logit(shrink(k, n, pp, K_BC))
    in_log = {}
    for key, (n, k) in inter.items():
        if n < INTER_MIN:
            continue
        s, b = key.split("||", 1)
        exp = s_log.get(s, L_mu) + (b_log.get(b, L_mu) - L_mu)
        in_log[key] = logit(shrink(k, n, sig(exp), K_INTER)) - exp

    # Write the train-split params where the real submission expects them, so we
    # exercise the actual model.py / labeling.py code paths.
    import json
    balias = {}
    for bid in audited:
        balias[norm(bid)] = bid
        balias[norm(bmeta.get(bid, {}).get("name", bid))] = bid
    params = {"version": "smoke", "epsilon": 0.01, "logit_global": L_mu,
              "subject_logit": s_log, "benchmark_logit": b_log,
              "benchmark_cond_logit": bc_log, "subject_benchmark_inter": in_log,
              "subject_alias": subj_alias, "subject_display": subj_disp,
              "benchmark_alias": balias}
    bak = os.path.join(SUB, "baseline_params.json")
    saved = open(bak).read() if os.path.exists(bak) else None
    json.dump(params, open(bak, "w"))
    try:
        model, labeling = load_submission()

        # ---- adaptive labeling: K per benchmark via acquisition_function -- #
        by_b = {}
        for i, row in enumerate(eval_rows):
            by_b.setdefault(row[1], []).append(i)
        revealed = set()
        for b, idxs in by_b.items():
            scored = sorted(
                idxs,
                key=lambda i: labeling.acquisition_function(_mk(eval_rows[i], subj_desc)),
                reverse=True)
            revealed.update(scored[:K_PER_BENCH])
        labeled = []
        for i in revealed:
            inp = _mk(eval_rows[i], subj_desc)
            inp["label"] = eval_rows[i][3]
            labeled.append(inp)

        # ---- score on the rest ------------------------------------------- #
        scored = [i for i in range(len(eval_rows)) if i not in revealed]
        eps = params["epsilon"]

        def loglik(ps):
            tot = 0.0
            for i, p in zip(scored, ps):
                y = eval_rows[i][3]
                p = min(max(p, eps), 1 - eps)
                tot += math.log(p) if y == 1 else math.log(1 - p)
            return tot / len(scored)

        def auc(ps):
            pos = [p for i, p in zip(scored, ps) if eval_rows[i][3] == 1]
            neg = [p for i, p in zip(scored, ps) if eval_rows[i][3] == 0]
            if not pos or not neg:
                return float("nan")
            allp = sorted([(p, 1) for p in pos] + [(p, 0) for p in neg])
            r, i = 0.0, 0
            while i < len(allp):
                j = i
                while j < len(allp) and allp[j][0] == allp[i][0]:
                    j += 1
                avg = (i + 1 + j) / 2.0
                for k in range(i, j):
                    if allp[k][1] == 1:
                        r += avg
                i = j
            return (r - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg))

        base = [model.predict(_mk(eval_rows[i], subj_desc), None) for i in scored]
        cal = [model.predict(_mk(eval_rows[i], subj_desc), labeled) for i in scored]
        ref_glob = [p_g] * len(scored)
        ref_subj = []
        for i in scored:
            c = subj_tr.get(eval_rows[i][0])
            ref_subj.append((c[1] + 1) / (c[0] + 2) if c else p_g)
    finally:
        if saved is not None:
            open(bak, "w").write(saved)
        elif os.path.exists(bak):
            os.remove(bak)

    print(f"\n[smoke] train responses={n_all:,}  eval(scored)={len(scored):,}"
          f"  revealed labels={len(labeled)}  global rate={p_g:.4f}")
    print(f"[smoke] eval subjects seen-in-train: "
          f"{sum(1 for i in scored if eval_rows[i][0] in subj) }/{len(scored)}")
    print("\n  metric (higher = better)        mean-loglik     AUC")
    print("  " + "-" * 48)
    for name, ps in (("reference: global majority", ref_glob),
                     ("reference: per-subject mean", ref_subj),
                     ("baseline (no labels)", base),
                     ("baseline + adaptive labels", cal)):
        print(f"  {name:<30} {loglik(ps):>10.4f}  {auc(ps):>7.4f}")
    print("\n  Beating 'per-subject mean' is the bar a credible content/structure"
          "\n  aware predictor must clear; 'baseline + adaptive labels' is the"
          "\n  submission's scored configuration.\n")


def _mk(row, subj_desc):
    sid, bkey, cond, _y, item_content, bench_name = row
    return {"benchmark": bench_name,
            "condition": "none" if cond == "none" else cond,
            "subject_content": subj_desc.get(sid, sid),
            "item_content": item_content}


if __name__ == "__main__":
    sys.exit(main())
