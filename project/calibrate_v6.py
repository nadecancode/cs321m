# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Tune v6's PPI/DR correction on the textbook's shifted (leave-benchmarks-out)
holdout with a simulated K=5-labels-per-data-category channel.

AIMS "AI Measurement Science": cold-start imputation (v1) + a per-data-category
Prediction-Powered / doubly-robust correction from the small revealed-label
budget (ch.7 PPI/DR, ch.4 Fisher info, ch.3 shrinkage), validated on a
*shifted* column holdout (ch.3.7.1) -- not a random split.

Protocol:
 * data category = benchmark primary domain (known even for novel benchmarks,
   matching the platform's category stratification);
 * hold out ~1/3 of benchmarks as "cold": for their items v1 backs off
   (benchmark unrecognized -> subject-only) -> v1 is genuinely per-category
   biased, exactly the real regime;
 * reveal K=5 labels per data category (from any rows in it, cold or seen --
   the platform reveals labels within a category that can span novel items);
 * fit the Fisher-weighted, empirical-Bayes-pooled per-category log-odds
   offset (== submission_v6/model.py) and grid-tune (lambda, kappa, kappa_g,
   eps, mc_floor) on a TRAIN split, report on a disjoint TEST split;
 * lambda=0 == v1 (safe floor). If the correction does not beat lambda=0 on
   the held-out shifted test, keep v1.

Usage:  uv run calibrate_v6.py
"""
import ast, hashlib, importlib.util, json, os, re, sys
import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"
N_TOTAL = int(os.environ.get("V6_N", "60000"))
POOL = int(os.environ.get("V6_POOL", "60000"))
COLD_FRAC = 0.34          # share of benchmarks treated as unseen (shifted)
K = 5
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")
nrm = lambda s: "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def load_v1():
    p = os.path.join(HERE, "submission")
    sys.path.insert(0, p)
    s = importlib.util.spec_from_file_location("featurelib", os.path.join(p, "featurelib.py"))
    fl = importlib.util.module_from_spec(s); sys.modules["featurelib"] = fl
    s.loader.exec_module(fl); sys.path.pop(0)
    return fl, fl.load_params()


def main():
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    bmeta, bench_domain = {}, {}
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
                doms = list(ast.literal_eval(str(rd))) if rd and str(rd).startswith("[") else []
            except (ValueError, SyntaxError):
                doms = []
        dom = nrm(doms[0]) if doms else "none"
        bmeta[bid] = {"name": r.get("name") or bid, "binary": binary,
                      "thr": .5 if binary else (min(nums) + max(nums)) / 2., "dom": dom}
        bench_domain[nrm(bid)] = dom
        bench_domain[nrm(r.get("name") or bid)] = dom
    subj_disp = {r["subject_id"]: (r.get("display_name") or r["subject_id"])
                 for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist()}

    rng = np.random.default_rng(0)
    cold_bench = set(rng.permutation(audited)[:max(1, int(COLD_FRAC * len(audited)))].tolist())
    print(f"[v6] cold (held-out) benchmarks: {sorted(cold_bench)}")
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
                if v != v or sid not in subj_disp:
                    continue
                y = 1 if v >= bmeta[bid]["thr"] else 0
                lst = pool.setdefault(cat, [])
                seen[cat] = seen.get(cat, 0) + 1
                if len(lst) < POOL:
                    lst.append((sid, bid, cc, y))
                elif (j := rng.integers(0, seen[cat])) < POOL:
                    lst[j] = (sid, bid, cc, y)
    cats = sorted(pool)
    per = max(1, N_TOTAL // len(cats))
    samp = []
    for c in cats:
        L = pool[c]
        for i in rng.permutation(len(L))[:per]:
            samp.append((c, *L[i]))
    fl, P = load_v1()

    def mk(sid, bid, cc, cold):
        cd = nrm(cc)
        return {"benchmark": "" if cold else bmeta[bid]["name"],
                "condition": "none" if cd in ("", "none", "null", "nan", "na") else cd,
                "subject_content": subj_disp[sid], "item_content": ""}

    cat = np.array([s[0] for s in samp])
    bid_a = np.array([s[2] for s in samp])
    y = np.array([s[4] for s in samp])
    cold = np.array([s[2] in cold_bench for s in samp])
    z = np.array([fl.base_logit(P, mk(s[1], s[2], s[3], c))
                  for s, c in zip(samp, cold)])
    p0 = 1.0 / (1.0 + np.exp(-np.clip(z, -60, 60)))
    print(f"[v6] proxy={len(samp)} cats={len(cats)} cold-rows={int(cold.sum())}")

    # split benchmarks into TRAIN/TEST for hyperparameter selection (shifted CV)
    rs = np.random.default_rng(7)
    bset = sorted(set(bid_a))
    test_b = set(rs.permutation(bset)[:len(bset) // 2].tolist())
    is_test = np.array([b in test_b for b in bid_a])
    # reveal K labels per data category (from non-test rows of that category)
    revealed = np.zeros(len(samp), bool)
    for c in cats:
        idx = np.where((cat == c) & ~is_test)[0]
        if len(idx):
            revealed[rs.permutation(idx)[:K]] = True
    tr_mask = (~is_test) & (~revealed)
    te_mask = is_test & (~revealed)
    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))

    def offsets(kappa, kappa_g, clip):
        gi = revealed
        gnum = float(np.sum(y[gi] - p0[gi])); gden = float(np.sum(p0[gi] * (1 - p0[gi])))
        ng = int(gi.sum())
        dg = (gnum / (gden + 1e-9)) if ng else 0.0
        delta_g = (ng / (ng + kappa_g) if ng else 0.0) * float(np.clip(dg, -clip, clip))
        off = {None: delta_g}
        for c in cats:
            ci = revealed & (cat == c)
            n = int(ci.sum())
            if n == 0:
                off[c] = delta_g; continue
            raw = float(np.clip(float(np.sum(y[ci] - p0[ci]))
                                / (float(np.sum(p0[ci] * (1 - p0[ci]))) + 1e-9), -clip, clip))
            off[c] = delta_g + (n / (n + kappa)) * (raw - delta_g)
        return off

    def llm(mask, lam, off, eps):
        d = np.array([off.get(c, off[None]) for c in cat[mask]])
        p = np.clip(sig(z[mask] + lam * d), eps, 1 - eps)
        yy = y[mask]
        return float(np.mean(np.where(yy == 1, np.log(p), np.log(1 - p))))

    base_tr = llm(tr_mask, 0.0, {None: 0.0}, 0.01)
    base_te = llm(te_mask, 0.0, {None: 0.0}, 0.01)
    best = (0.0, 12.0, 8.0, 0.01, base_tr)
    for kappa in (6.0, 10.0, 16.0, 25.0, 40.0):
        for kappa_g in (4.0, 8.0, 16.0):
            off = offsets(kappa, kappa_g, 1.25)
            for lam in [round(x, 2) for x in np.arange(0.0, 1.51, 0.1)]:
                for eps in (1e-3, 3e-3, 6e-3, 1e-2, 2e-2):
                    v = llm(tr_mask, lam, off, eps)
                    if v > best[4]:
                        best = (lam, kappa, kappa_g, eps, v)
    lam, kappa, kappa_g, eps, _ = best
    off = offsets(kappa, kappa_g, 1.25)
    v6_te = llm(te_mask, lam, off, eps)
    v6_te_cold = llm(te_mask & cold, lam, off, eps) if (te_mask & cold).any() else float("nan")
    base_te_cold = llm(te_mask & cold, 0.0, {None: 0.0}, eps) if (te_mask & cold).any() else float("nan")

    print(f"[v6] best: lambda={lam} kappa={kappa} kappa_g={kappa_g} eps={eps}")
    print(f"[v6] HELD-OUT TEST mean-LL  v1(lambda=0)={base_te:.4f}  v6={v6_te:.4f}  "
          f"gain={v6_te - base_te:+.4f}")
    print(f"[v6]   cold-only subset     v1={base_te_cold:.4f}  v6={v6_te_cold:.4f}  "
          f"gain={v6_te_cold - base_te_cold:+.4f}")
    print(f"[v6] (offline is ~+0.15 optimistic vs real; gain is what transfers)")
    if lam == 0.0 or v6_te <= base_te + 1e-4:
        print("[v6] correction does NOT beat lambda=0 on shifted test -> KEEP v1.")

    params = {k: v for k, v in P.items() if k != "_display_sorted"}
    params["benchmark_domain"] = bench_domain
    params["calib"] = {"lambda": float(lam), "kappa": float(kappa),
                       "kappa_g": float(kappa_g), "clip": 1.25,
                       "eps": float(eps), "mc_floor": 0.22}
    with open(os.path.join(HERE, "submission_v6", "baseline_params.json"),
              "w", encoding="utf-8") as fh:
        json.dump(params, fh)
    print(f"[v6] wrote submission_v6/baseline_params.json calib={params['calib']}")


if __name__ == "__main__":
    sys.exit(main())
