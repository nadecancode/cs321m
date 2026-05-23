# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Faithful offline evaluator — mirrors the Codabench scoring protocol so the
offline metric actually predicts the leaderboard.

Why the old smoke_test was optimistic (offline v1 -0.56 vs real -0.67): it
sampled responses ~proportionally, so huge benchmarks (mmbench/ultrafeedback)
dominated the mean. The platform instead samples a fixed N per round
**stratified so each data category contributes an approximately equal share**
(spec 2.1), which up-weights hard categories (HLE, cybench) -> lower loglik.

This evaluator replicates the platform:
  * data category = benchmark primary domain (spec: "categories group related
    benchmarks"); configurable to per-benchmark via EVAL_CAT=benchmark;
  * each round: N pairs, equal share per category, subjects all seen,
    item-level sampling (item cold-start is automatic for v1 — no item params;
    for v3 the item-net generalizes via text);
  * adaptive channel: top-K labels per category via the submission's
    acquisition_function (else random), passed to predict();
  * metric = mean log-likelihood on the returned probabilities, averaged over
    rounds (round-to-round resampling, like the platform).

It runs the SHIPPED submission code unchanged (submission/ = v1,
submission_v2/ = v2, submission_v3/ = v3) and prints each against the known
real anchors so we can confirm the harness is representative before trusting
it to choose a better model.

Usage:  uv run eval_faithful.py [v1 v3 ...]      (default: v1 v3)
Env:    EVAL_ROUNDS=6  EVAL_N=5000  EVAL_K=5  EVAL_CAT=domain|benchmark
        EVAL_POOL=60000  EVAL_SUBJ_TPL="{name}"|"Name: {name}"
"""
import importlib.util
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"
ROUNDS = int(os.environ.get("EVAL_ROUNDS", "6"))
N = int(os.environ.get("EVAL_N", "5000"))
K = int(os.environ.get("EVAL_K", "5"))
CAT = os.environ.get("EVAL_CAT", "domain")            # domain | benchmark
POOL = int(os.environ.get("EVAL_POOL", "60000"))      # reservoir per category
SUBJ_TPL = os.environ.get("EVAL_SUBJ_TPL", "{name}")
ANCHORS = {"v1": -0.67, "v3": -0.71}                  # known real leaderboard
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")
nrm = lambda s: "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def load_sub(name):
    d = {"v1": "submission", "v2": "submission_v2", "v3": "submission_v3",
         "v4": "submission_v4", "v7": "submission_v7",
         "v8": "submission_v8",
         "v9": "submission_v9_a05", "v9a03": "submission_v9_a03",
         "v9a05": "submission_v9_a05", "v9a07": "submission_v9_a07"}[name]
    p = os.path.join(HERE, d)
    sys.path.insert(0, p)
    for mod in ("featurelib", "featurelib_v2", "featurelib_v3"):
        fp = os.path.join(p, mod + ".py")
        if os.path.exists(fp):
            s = importlib.util.spec_from_file_location(mod, fp)
            m = importlib.util.module_from_spec(s)
            sys.modules[mod] = m
            s.loader.exec_module(m)
    out = {}
    for ent in ("model", "labeling"):
        fp = os.path.join(p, ent + ".py")
        if os.path.exists(fp):
            s = importlib.util.spec_from_file_location(f"{name}_{ent}", fp)
            m = importlib.util.module_from_spec(s)
            s.loader.exec_module(m)
            out[ent] = m
    sys.path.pop(0)
    return out


def main():
    which = sys.argv[1:] or ["v1", "v3"]
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)

    bmeta = {}
    for r in pq.read_table(hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")).to_pylist():
        bid = r["benchmark_id"]
        nums = [float(x) for x in _NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        rd = r.get("domain")
        if isinstance(rd, (list, tuple, np.ndarray)):
            doms = list(rd)
        else:
            try:
                import ast
                doms = list(ast.literal_eval(str(rd))) if rd and str(rd).startswith("[") else []
            except (ValueError, SyntaxError):
                doms = []
        bmeta[bid] = {"name": r.get("name") or bid, "binary": binary,
                      "thr": 0.5 if binary else (min(nums) + max(nums)) / 2.0,
                      "dom": nrm(doms[0]) if doms else "none"}

    subj_disp = {}
    for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist():
        subj_disp[r["subject_id"]] = r.get("display_name") or r["subject_id"]
    items = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            items[iid] = c or ""

    def cat_of(bid):
        return bmeta[bid]["dom"] if CAT == "domain" else nrm(bid)

    # reservoir-sample a balanced pool per data category
    rng = np.random.default_rng(0)
    pool = {}                                          # cat -> list of rows
    seen = {}
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        cat = cat_of(bid)
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"], d["item_id"]):
                try:
                    v = float(rr)
                except (TypeError, ValueError):
                    continue
                if v != v or sid not in subj_disp or iid not in items:
                    continue
                y = 1 if v >= bmeta[bid]["thr"] else 0
                row = (sid, bid, cc, iid, y)
                lst = pool.setdefault(cat, [])
                seen[cat] = seen.get(cat, 0) + 1
                if len(lst) < POOL:
                    lst.append(row)
                else:                                  # reservoir
                    j = rng.integers(0, seen[cat])
                    if j < POOL:
                        lst[j] = row
    cats = sorted(pool)
    print(f"[eval] categories({CAT})={len(cats)}  pool sizes="
          f"{ {c: len(pool[c]) for c in cats} }")

    def mk_input(row):
        sid, bid, cc, iid, _ = row
        cond = nrm(cc)
        return {"benchmark": bmeta[bid]["name"],
                "condition": "none" if cond in ("", "none", "null", "nan", "na") else cond,
                "subject_content": SUBJ_TPL.format(name=subj_disp[sid]),
                "item_content": items[iid]}

    per_cat = max(1, N // len(cats))
    results = {w: [] for w in which}
    subs = {w: load_sub(w) for w in which}

    for rd in range(ROUNDS):
        rrng = np.random.default_rng(100 + rd)
        round_rows, labeled_by_cat = [], {}
        for c in cats:
            lst = pool[c]
            idx = rrng.permutation(len(lst))[:per_cat + K]
            picks = [lst[i] for i in idx]
            labeled_by_cat[c] = picks[:K]
            round_rows += [(c, p) for p in picks[K:]]
        for w in which:
            model = subs[w]["model"]
            acq = subs[w].get("labeling")
            # adaptive channel: top-K per category via acquisition_function
            labeled = []
            for c in cats:
                cand = labeled_by_cat[c]
                ins = [mk_input(p) for p in cand]
                if acq is not None:
                    try:
                        sc = [float(acq.acquisition_function(x)) for x in ins]
                    except Exception:
                        sc = [0.0] * len(ins)
                else:
                    sc = list(rrng.random(len(ins)))
                order = np.argsort(sc)[::-1][:K]
                for o in order:
                    d = dict(ins[o]); d["label"] = int(cand[o][4])
                    labeled.append(d)
            ll = 0.0
            n = 0
            for c, row in round_rows:
                p = model.predict(mk_input(row), labeled)
                p = min(max(float(p), 1e-12), 1 - 1e-12)
                y = row[4]
                ll += np.log(p) if y == 1 else np.log(1 - p)
                n += 1
            results[w].append(ll / n)
        print(f"[eval] round {rd}: " + "  ".join(
            f"{w}={np.mean(results[w][-1]):.4f}" for w in which))

    print("\n  submission   mean-loglik (faithful)   real anchor   gap")
    print("  " + "-" * 56)
    for w in which:
        m = float(np.mean(results[w])); s = float(np.std(results[w]))
        a = ANCHORS.get(w)
        gap = f"{m - a:+.3f}" if a is not None else "  n/a"
        an = f"{a:.2f}" if a is not None else " n/a"
        print(f"  {w:<10} {m:>10.4f} ± {s:.3f}        {an:>6}      {gap}")
    print(f"\n  protocol: CAT={CAT} N={N} K={K} ROUNDS={ROUNDS} "
          f"SUBJ_TPL={SUBJ_TPL!r}")
    print("  -> harness is trustworthy when v1/v3 reproduce the real anchors.")


if __name__ == "__main__":
    sys.exit(main())
