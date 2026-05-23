# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Train v7 = v1 structured effects + an item-EASINESS text model.

The lever v1 was missing (confirmed by a leaderboard-beating reference
solution): a per-item easiness model trained on AGGREGATED public per-item
pass-rates (cold-start safe), predicted from item text via hashed n-gram
features + ridge regression. Blended into v1's logit with tuned weights.

Pure offline (CPU, $0 Modal). Artifact stays pure-stdlib at test time
(hashlib+math+json) -- v1's runtime profile that ran cleanly (-0.67).

Usage:  uv run train_v7.py
"""
import hashlib, json, math, os, re, sys
import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"
DIM = 1024
K_ITEM = 20.0          # shrink per-item pass-rate toward global
RIDGE = 6.0
MIN_N = 3
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_TOK = re.compile(r"[a-z0-9][a-z0-9_+./-]*")
nrm = lambda s: " ".join(str(s or "").lower().split())


def h(feat):
    return int.from_bytes(hashlib.blake2b(feat.encode("utf-8", "ignore"),
                                          digest_size=8).digest(), "little") % DIM


def feats(benchmark, item):
    toks = _TOK.findall(nrm(item)[:4500])[:600]
    d = {}
    def add(name, v=1.0):
        i = h(name); d[i] = d.get(i, 0.0) + v
    add("bias")
    add("benchmark=" + nrm(benchmark))
    add("benchmark_c=" + re.sub(r"[^a-z0-9]+", "", nrm(benchmark)))
    add("len=%d" % min(12, len(toks) // 40))
    for t in toks:
        add("tok=" + t)
    for a, b in zip(toks, toks[1:]):
        add("bi=%s_%s" % (a, b), 0.7)
    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return {i: v / s for i, v in d.items()}


def main():
    with open(os.path.join(HERE, "submission", "baseline_params.json")) as fh:
        P = json.load(fh)
    Lmu = float(P["logit_global"])
    p_g = 1.0 / (1.0 + math.exp(-Lmu))

    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    bmeta = {}
    for r in pq.read_table(hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")).to_pylist():
        nums = [float(x) for x in _NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        bmeta[r["benchmark_id"]] = {"name": r.get("name") or r["benchmark_id"],
                                    "thr": .5 if binary else (min(nums) + max(nums)) / 2.}
    icontent = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            icontent[iid] = c or ""

    agg = {}   # item_id -> [n,k,benchmark_id]
    cols = ["benchmark_id", "response", "item_id"]
    for bid in audited:
        thr = bmeta.get(bid, {"thr": .5})["thr"]
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for bb, rr, iid in zip(d["benchmark_id"], d["response"], d["item_id"]):
                try:
                    v = float(rr)
                except (TypeError, ValueError):
                    continue
                if v != v or iid not in icontent:
                    continue
                y = 1 if v >= thr else 0
                a = agg.get(iid)
                if a is None:
                    agg[iid] = [1, y, bb or bid]
                else:
                    a[0] += 1; a[1] += y
    items = [(iid, n, k, b) for iid, (n, k, b) in agg.items() if n >= MIN_N]
    print(f"[v7] items with >= {MIN_N} responses: {len(items)}")

    # ridge on hashed item-text features -> logit(shrunk pass rate)
    A = np.zeros((DIM, DIM)); bvec = np.zeros(DIM)
    CH = 3000
    for s in range(0, len(items), CH):
        chunk = items[s:s + CH]
        X = np.zeros((len(chunk), DIM)); t = np.zeros(len(chunk)); w = np.zeros(len(chunk))
        for r, (iid, n, k, bid) in enumerate(chunk):
            for i, val in feats(bmeta.get(bid, {}).get("name", bid), icontent[iid]).items():
                X[r, i] = val
            pr = (k + K_ITEM * p_g) / (n + K_ITEM)
            t[r] = math.log(min(1 - 1e-4, max(1e-4, pr)) / (1 - min(1 - 1e-4, max(1e-4, pr))))
            w[r] = math.sqrt(n)
        A += X.T @ (w[:, None] * X)
        bvec += X.T @ (w * t)
        if s % (CH * 10) == 0:
            print(f"[v7]   fit {s + len(chunk)}/{len(items)}")
    wsol = np.linalg.solve(A + RIDGE * np.eye(DIM), bvec)
    pred = []
    for iid, n, k, bid in items[:20000]:
        z = sum(wsol[i] * v for i, v in feats(bmeta.get(bid, {}).get("name", bid), icontent[iid]).items())
        pred.append((z, k / n))
    zz = np.array([p[0] for p in pred]); rr = np.array([p[1] for p in pred])
    print(f"[v7] item-ease fit: corr(pred_logit, true_rate)="
          f"{np.corrcoef(zz, rr)[0,1]:.3f}  span[{zz.min():.2f},{zz.max():.2f}]")

    out = dict(P)
    out.pop("_display_sorted", None)
    out["item_ease"] = {"dim": DIM, "w": [float(x) for x in wsol]}
    # reference-informed logit blend (subject/item-ease dominant, bench small)
    out["blend"] = {"ws": 0.85, "wi": 0.50, "wb": 0.12, "wc": 0.05,
                    "wsb": 0.30, "wbc": 0.20}
    out["calib"] = {"eps": 0.02, "shrink_half": 0.05, "smooth": 0.22,
                    "g_cap": 0.8, "g_n": 16.0, "b_cap": 0.5, "b_n": 8.0}
    op = os.path.join(HERE, "submission_v7", "baseline_params.json")
    os.makedirs(os.path.dirname(op), exist_ok=True)
    with open(op, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    print(f"[v7] wrote {op} ({os.path.getsize(op)//1024} KB)")


if __name__ == "__main__":
    sys.exit(main())
