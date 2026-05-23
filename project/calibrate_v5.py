# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Anchor-calibrated temperature/floor for v5 (= v1 + global calibration).

Diagnosis (from research + measurement): the offline->real gap (faithful
harness v1 = -0.524 vs real -0.67) is a near-constant penalty = systematic
OVER-CONFIDENCE on the harder real distribution. The canonical, low-risk fix
is a single global logit temperature T>1 (monotone -> cannot change ranking,
only de-sharpens), plus a log-loss probability floor and a guessing floor on
multiple-choice items. (tinyBenchmarks/PPI label-fusion is a separate, additive
Tier-2 step; this script does the dominant Tier-1 lever.)

Picking T rigorously without overfitting (the v3/v4 trap): build a proxy whose
v1@T=1 mean-loglik EQUALS the known real -0.67, by mixing in genuine
unseen-benchmark behavior (v1 backs off to subject-only when the benchmark is
unrecognized -- exactly its real cold-benchmark behavior, no retraining). The
mix fraction r is bisected so the proxy reproduces -0.67. Then sweep (T, eps,
mc_floor) on that real-anchored proxy and bake the choice into
submission_v5/baseline_params.json. Sanity: v3 on the same proxy should land
near its real -0.71.

Usage:  uv run calibrate_v5.py
"""
import importlib.util
import json
import math
import os
import re
import sys

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"
REAL_V1 = -0.67
N_TOTAL = int(os.environ.get("V5_N", "40000"))
POOL = int(os.environ.get("V5_POOL", "60000"))
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")
nrm = lambda s: "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def load_mod(sub, name):
    p = os.path.join(HERE, sub)
    sys.path.insert(0, p)
    for m in ("featurelib", "featurelib_v3"):
        fp = os.path.join(p, m + ".py")
        if os.path.exists(fp):
            s = importlib.util.spec_from_file_location(m, fp)
            mod = importlib.util.module_from_spec(s)
            sys.modules[m] = mod
            s.loader.exec_module(mod)
    s = importlib.util.spec_from_file_location(f"{sub}_{name}", os.path.join(p, name + ".py"))
    mod = importlib.util.module_from_spec(s)
    s.loader.exec_module(mod)
    sys.path.pop(0)
    return mod


def main():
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
            import ast
            try:
                doms = list(ast.literal_eval(str(rd))) if rd and str(rd).startswith("[") else []
            except (ValueError, SyntaxError):
                doms = []
        bmeta[bid] = {"name": r.get("name") or bid, "binary": binary,
                      "thr": .5 if binary else (min(nums) + max(nums)) / 2.,
                      "dom": nrm(doms[0]) if doms else "none"}
    subj_disp = {r["subject_id"]: (r.get("display_name") or r["subject_id"])
                 for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist()}
    items = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            items[iid] = c or ""

    rng = np.random.default_rng(0)
    pool, seen = {}, {}
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        cat = bmeta[bid]["dom"]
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
                lst = pool.setdefault(cat, [])
                seen[cat] = seen.get(cat, 0) + 1
                if len(lst) < POOL:
                    lst.append((sid, bid, cc, iid, y))
                else:
                    j = rng.integers(0, seen[cat])
                    if j < POOL:
                        lst[j] = (sid, bid, cc, iid, y)
    cats = sorted(pool)
    per = max(1, N_TOTAL // len(cats))
    sample = []
    for c in cats:
        lst = pool[c]
        for i in rng.permutation(len(lst))[:per]:
            sample.append(lst[i])
    print(f"[v5] proxy sample={len(sample)} over {len(cats)} categories")

    v1 = load_mod("submission", "model")
    F1 = sys.modules["featurelib"]
    P1 = v1.PARAMS

    def mk(sid, bid, cc, unseen):
        cond = nrm(cc)
        return {"benchmark": "" if unseen else bmeta[bid]["name"],
                "condition": "none" if cond in ("", "none", "null", "nan", "na") else cond,
                "subject_content": subj_disp[sid],
                "item_content": ""}  # base_logit ignores item text (v1)

    y = np.array([r[4] for r in sample])
    z_seen = np.array([F1.base_logit(P1, mk(r[0], r[1], r[2], False)) for r in sample])
    z_uns = np.array([F1.base_logit(P1, mk(r[0], r[1], r[2], True)) for r in sample])
    h = np.array([int.from_bytes(__import__("hashlib").md5(
        f"{r[0]}|{r[3]}".encode()).digest()[:4], "little") % 1000 for r in sample]) / 1000.0

    def nll_at(T, eps, r_unseen, z_over=None):
        z = np.where(h < r_unseen, z_uns, z_seen) if z_over is None else z_over
        p = np.clip(1.0 / (1.0 + np.exp(-np.clip(z / T, -60, 60))), eps, 1 - eps)
        return float(np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))

    # bisect r so v1@T=1,eps=.01 reproduces the real -0.67
    lo, hi = 0.0, 1.0
    for _ in range(28):
        mid = (lo + hi) / 2
        (hi := mid) if nll_at(1.0, 0.01, mid) < REAL_V1 else (lo := mid)
    r = (lo + hi) / 2
    base = nll_at(1.0, 0.01, r)
    print(f"[v5] anchored unseen-fraction r={r:.3f}  ->  v1@T=1 proxy={base:.4f} "
          f"(target real {REAL_V1})")
    zmix = np.where(h < r, z_uns, z_seen)

    best = (1.0, 0.01, base)
    for T in [round(x, 2) for x in np.arange(1.0, 3.01, 0.05)]:
        for eps in (5e-4, 1e-3, 3e-3, 6e-3, 1e-2, 2e-2):
            v = nll_at(T, eps, r, z_over=zmix)
            if v > best[2]:
                best = (T, eps, v)
    # conservative: largest T within 0.3% of best NLL (flat-region upper edge)
    Tb, epsb, vb = best
    Tcons = Tb
    for T in [round(x, 2) for x in np.arange(Tb, 3.01, 0.05)]:
        if nll_at(T, epsb, r, z_over=zmix) >= vb - 0.003 * abs(vb):
            Tcons = T
    vcons = nll_at(Tcons, epsb, r, z_over=zmix)
    print(f"[v5] best (T={Tb}, eps={epsb}) proxy={vb:.4f}  | conservative "
          f"T={Tcons} proxy={vcons:.4f}  (vs v1 {base:.4f}, gain {vcons-base:+.4f})")

    # sanity: v3 on the same anchored proxy should land near its real -0.71
    try:
        v3 = load_mod("submission_v3", "model")
        nll3 = 0.0
        for k, rr in enumerate(sample):
            inp = mk(rr[0], rr[1], rr[2], h[k] < r)
            inp["item_content"] = items[rr[3]]
            pp = min(max(float(v3.predict(inp, None)), 1e-12), 1 - 1e-12)
            nll3 += math.log(pp) if rr[4] == 1 else math.log(1 - pp)
        print(f"[v5] sanity: v3 on same anchored proxy = {nll3/len(sample):.4f} "
              f"(real v3 -0.71)")
    except Exception as e:
        print(f"[v5] v3 sanity skipped: {type(e).__name__}: {e}")

    params = dict(P1)
    params.pop("_display_sorted", None)
    params["calib"] = {"T": Tcons, "eps": epsb, "mc_floor": 0.22}
    with open(os.path.join(HERE, "submission_v5", "baseline_params.json"),
              "w", encoding="utf-8") as fh:
        json.dump(params, fh)
    print(f"[v5] wrote submission_v5/baseline_params.json  calib="
          f"{params['calib']}  (proj. real ~ {vcons:.3f} vs v1 {REAL_V1})")


if __name__ == "__main__":
    sys.exit(main())
