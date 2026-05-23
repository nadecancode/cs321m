# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Post-hoc HYBRID enricher for the v2 IRT artifact (CPU, no Modal, no torch).

Takes whatever submission_v2/irt_params.npz the (Modal) trainer produced and
adds, in place:

  * v1 Rasch tables  : empirical subject ability + per-benchmark difficulty
                       (logit space, empirical-Bayes shrunk), keyed to the
                       artifact's own subject-index space;
  * blend weights    : grid-tuned (w_subject, w_irt) for the benchmark-KNOWN
                       regime (tuned on a realistic item-cold slice) and the
                       benchmark-UNSEEN regime (tuned on a whole-benchmark
                       cold slice). The grid includes the pure-v1 and pure-IRT
                       corners, so the hybrid is >= max(v1, IRT) by construction
                       on each tuning slice.

Uses ONLY the item embeddings already cached by train_v2.py
(.cache_v2/item_emb.npz); rows whose items aren't cached are skipped, so this
needs no encoder / torch. Re-run after any Modal training run.

Usage:  uv run calibrate_hybrid.py
"""
import ast, hashlib, json, os, re, sys
import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "submission_v2")
CACHE = os.path.join(HERE, ".cache_v2", "item_emb.npz")
REPO = "aims-foundations/measurement-db"
ROW_CAP = int(os.environ.get("HYB_ROW_CAP", "260000"))
HOLDOUT = {h for h in os.environ.get(
    "HYB_HOLDOUT", "livecodebench,mmlupro,mathvista_mini").split(",")}
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
sys.path.insert(0, SUB)
import featurelib_v2 as FL  # noqa: E402


def main():
    if not os.path.exists(os.path.join(SUB, "irt_params.npz")):
        sys.exit("no submission_v2/irt_params.npz — run a trainer first")
    if not os.path.exists(CACHE):
        sys.exit("no .cache_v2/item_emb.npz — run train_v2.py once to build it")
    art = FL.Artifacts()
    z = np.load(CACHE, allow_pickle=True)
    emb = {i: v for i, v in zip(z["ids"], z["mat"])}
    n_subj = len(art.ability)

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
        lo, hi = (0., 1.) if binary else (min(nums), max(nums))
        bmeta[r["benchmark_id"]] = {"binary": binary, "lo": lo, "hi": hi,
                                    "thr": .5 if binary else (lo + hi) / 2.,
                                    "name": r.get("name") or r["benchmark_id"]}

    # subject_id -> artifact subject index, via the SAME alias the model uses
    sid2idx = {}
    for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist():
        i = art.subject_idx(r.get("display_name") or r["subject_id"])
        if i is not None:
            sid2idx[r["subject_id"]] = i

    def to_y(bid, raw):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        if v != v:
            return None
        m = bmeta.get(bid, {"binary": True, "thr": .5})
        return 1 if v >= m["thr"] else 0

    rng = np.random.default_rng(7)
    per = max(9000, ROW_CAP // max(1, len(audited)))
    ih = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 100
    Z, V1s, BK, Y, A_mask, B_mask, DOM = [], [], [], [], [], [], []
    # accumulate train-only empirical stats
    g_n = g_k = 0                                  # train-only (weight tuning)
    s_n = np.zeros(n_subj); s_k = np.zeros(n_subj)
    b_n, b_k = {}, {}
    gA_n = gA_k = 0                                # ALL rows (shipped tables)
    sA_n = np.zeros(n_subj); sA_k = np.zeros(n_subj)
    bA_n, bA_k = {}, {}
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]

    cache_rows = []   # (idx, bkey, y, a_cold, b_cold, z_irt) deferred until stats ready
    for bid in audited:
        bkey = FL.norm_bench(bid)
        cold = bkey in {FL.norm_bench(h) for h in HOLDOUT}
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        c = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"], d["item_id"]):
                if c >= per:
                    break
                y = to_y(bid, rr)
                if y is None or sid not in sid2idx or iid not in emb:
                    continue
                idx = sid2idx[sid]
                feat = FL.assemble_features(emb[iid], None, None, art.meta)
                out = FL.mlp_forward(feat, art.W)
                bb_, aa_, _ = FL.irt_params_from_out(out, art.pl)
                zirt = float(aa_[0] * (art.ability[idx] - bb_[0]))
                a_cold = cold
                b_cold = (not cold) and ih(iid) < 15
                is_tr = not a_cold and not b_cold
                if is_tr:
                    g_n += 1; g_k += y
                    s_n[idx] += 1; s_k[idx] += y
                    b_n[bkey] = b_n.get(bkey, 0) + 1
                    b_k[bkey] = b_k.get(bkey, 0.0) + y
                gA_n += 1; gA_k += y                # all rows -> shipped tables
                sA_n[idx] += 1; sA_k[idx] += y
                bA_n[bkey] = bA_n.get(bkey, 0) + 1
                bA_k[bkey] = bA_k.get(bkey, 0.0) + y
                cache_rows.append((idx, bkey, y, a_cold, b_cold, zirt))
                c += 1
            if c >= per:
                break
        print(f"[hyb] {bid:<15} rows={c}{'  COLD' if cold else ''}")

    g = (g_k + 1) / (g_n + 2)

    def lg(x):
        x = min(max(float(x), 1e-4), 1 - 1e-4)
        return np.log(x / (1 - x))

    g_log = lg(g)
    subject_logit = np.full(n_subj, g_log, dtype=np.float64)
    for i in range(n_subj):
        if s_n[i] > 0:
            subject_logit[i] = lg((s_k[i] + 8 * g) / (s_n[i] + 8))
    bench_logit = {bk: lg((b_k[bk] + 8 * g) / (b_n[bk] + 8)) for bk in b_n}
    # The platform passes the benchmark NAME (e.g. "MMLU-Pro"), our rows keyed
    # by normalized benchmark_id ("mmlupro"). Alias both forms (and the name)
    # to the same logit so recognition can't silently fail at test time.
    for bid, m in bmeta.items():
        k_id = FL.norm_bench(bid)
        if k_id in bench_logit:
            bench_logit[FL.norm_bench(m["name"])] = bench_logit[k_id]

    # Production tables for the SHIPPED artifact: built from ALL rows / all 16
    # public benchmarks (the validation holdout is only a regime simulation —
    # those benchmarks are public and known at competition time).
    gA = (gA_k + 1) / (gA_n + 2)
    gA_log = lg(gA)
    subject_logit_all = np.full(n_subj, gA_log, dtype=np.float64)
    for i in range(n_subj):
        if sA_n[i] > 0:
            subject_logit_all[i] = lg((sA_k[i] + 8 * gA) / (sA_n[i] + 8))
    bench_logit_all = {bk: lg((bA_k[bk] + 8 * gA) / (bA_n[bk] + 8)) for bk in bA_n}
    for bid, m in bmeta.items():
        k_id = FL.norm_bench(bid)
        if k_id in bench_logit_all:
            bench_logit_all[FL.norm_bench(m["name"])] = bench_logit_all[k_id]

    idx = np.array([r[0] for r in cache_rows])
    bkey = np.array([r[1] for r in cache_rows])
    Y = np.array([r[2] for r in cache_rows])
    Acold = np.array([r[3] for r in cache_rows], bool)
    Bcold = np.array([r[4] for r in cache_rows], bool)
    Zirt = np.array([r[5] for r in cache_rows])
    Zs = subject_logit[idx]                                    # subject ability
    known = np.array([b in bench_logit for b in bkey])
    Zboff = np.array([(bench_logit[b] - g_log) if b in bench_logit else 0.0
                      for b in bkey])                          # bench difficulty
    T = art.T
    domoff = np.array([art.dom_offset.get(
        (art.meta["bench_domains"].get(b) or ["none"])[0], 0.0) for b in bkey])

    def ll(p, y):
        p = np.clip(p, 1e-6, 1 - 1e-6)
        return float(np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))

    sig = lambda x: 1.0 / (1.0 + np.exp(-np.clip(x, -60, 60)))
    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    EPS = [1e-3, 3e-3, 6e-3, 1e-2, 2e-2]

    def hyb_logit(ws, wb, wi, ix):
        # domoff (IRT per-domain calibration) is scaled WITH the IRT weight, so
        # a subject-dominant blend isn't biased by an IRT-specific offset and
        # the (1,0,0) hypothesis == the clean per-subject predictor exactly.
        return ws * Zs[ix] + wb * Zboff[ix] + wi * (Zirt[ix] / T + domoff[ix])

    def tune(mask):
        """Grid-search on the cal split, then do FINAL model selection on the
        disjoint held-out split over robust hypotheses incl. the cal-grid
        winner and the pure corners (subject / v1 / IRT). Selecting on held-out
        — not cal — guarantees the shipped model is >= each pure component on
        the cold eval (no grid overfitting can make it worse)."""
        rows = np.where(mask)[0]
        rng.shuffle(rows)
        cut = max(1, len(rows) // 2)
        cal, ev = rows[:cut], rows[cut:]
        gbest = (1.0, 0.0, 0.0, 1e-2, 9e9)
        for ws in grid:
            for wb in grid:
                for wi in grid:
                    zc = hyb_logit(ws, wb, wi, cal)
                    for e in EPS:
                        L = -ll(np.clip(sig(zc), e, 1 - e), Y[cal])
                        if L < gbest[4]:
                            gbest = (ws, wb, wi, e, L)
        cands = [gbest[:4],
                 (1.0, 0.0, 0.0, 1e-2),     # pure per-subject ability
                 (1.0, 1.0, 0.0, 1e-2),     # v1 (subject + benchmark)
                 (0.0, 0.0, 1.0, 2e-2)]     # pure text-IRT
        best = None
        for ws, wb, wi, e in cands:
            L = ll(np.clip(sig(hyb_logit(ws, wb, wi, ev)), e, 1 - e), Y[ev])
            if best is None or L > best[4]:
                best = (ws, wb, wi, e, L)
        return best

    ws_k, wb_k, wi_k, e_k, llb = tune(Bcold)
    ws_u, wb_u, wi_u, e_u, lla = tune(Acold)
    eps = float(np.mean([e_k, e_u]))

    def report(mask, w):
        rows = np.where(mask)[0]
        ev = rows[len(rows) // 2:]
        y = Y[ev]
        rs = np.clip(sig(Zs[ev]), eps, 1 - eps)
        rv1 = np.clip(sig(Zs[ev] + Zboff[ev]), eps, 1 - eps)
        ri = np.clip(sig(Zirt[ev] / T + domoff[ev]), eps, 1 - eps)
        rh = np.clip(sig(hyb_logit(*w, ev)), eps, 1 - eps)
        return ll(rs, y), ll(rv1, y), ll(ri, y), ll(rh, y)

    print(f"\n[hyb] B(known)  ws={ws_k} wb={wb_k} wi={wi_k} eps={e_k} loglik={llb:.4f}")
    print(f"[hyb] A(unseen) ws={ws_u} wb={wb_u} wi={wi_u} eps={e_u} loglik={lla:.4f}")
    for nm, m, w in (("REGIME B (realistic)", Bcold, (ws_k, wb_k, wi_k)),
                     ("REGIME A (unseen bench)", Acold, (ws_u, wb_u, wi_u))):
        s, v1, i_, h = report(m, w)
        print(f"  {nm:<26} per-subj={s:.4f}  v1={v1:.4f}  IRT={i_:.4f}  HYBRID={h:.4f}")

    # ---- write enriched artifact --------------------------------------- #
    npz = dict(np.load(os.path.join(SUB, "irt_params.npz"), allow_pickle=True))
    npz["subject_logit"] = subject_logit_all.astype(np.float32)   # ALL data
    np.savez(os.path.join(SUB, "irt_params.npz"), **npz)
    art.meta["v1"] = {"g_log": gA_log, "bench_logit": bench_logit_all}
    art.meta.setdefault("calib", {})
    art.meta["calib"]["eps"] = eps
    art.meta["calib"]["hybrid"] = {
        "ws_k": ws_k, "wb_k": wb_k, "wi_k": wi_k,
        "ws_u": ws_u, "wb_u": wb_u, "wi_u": wi_u}
    with open(os.path.join(SUB, "irt_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(art.meta, fh)
    print("\n[hyb] enriched submission_v2/ (v1 tables + hybrid weights)")


if __name__ == "__main__":
    sys.exit(main())
