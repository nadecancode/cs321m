# /// script
# requires-python = ">=3.10"
# dependencies = ["torch-measure","sentence-transformers","pyarrow","huggingface_hub","pyyaml","numpy"]
# ///
"""Train v2 = the organizers' amortized 2PL IRT (torch_measure.AmortizedIRT).

Pipeline (PGE Stage 1 + 2a, per arXiv:2503.13335):
  * subject ability theta = free per-subject parameter (all test subjects seen);
  * item params (b, a) = item_net(features), features =
    [ MiniLM(item_text) | benchmark 1-hot | domain multi-hot | flags ];
  * fit by MLE/BCE (== the competition metric's negative);
  * honest LEAVE-BENCHMARKS-OUT validation (whole benchmarks held out) so the
    number reflects true item/benchmark cold-start;
  * calibrate (global temperature + per-domain shrunk offset + clip eps) on a
    disjoint cold slice;
  * export numpy artifacts into submission_v2/ (no torch_measure at test).

CPU-only, $0 Modal. Knobs via env: V2_ROW_CAP, V2_EPOCHS, V2_HOLDOUT.

Usage:  uv run train_v2.py
"""
import ast, hashlib, json, os, re, sys, time
import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.join(HERE, "submission_v2")
CACHE = os.path.join(HERE, ".cache_v2")
os.makedirs(CACHE, exist_ok=True)
sys.path.insert(0, SUB)
import featurelib_v2 as FL  # noqa: E402

REPO = "aims-foundations/measurement-db"
ST_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
ROW_CAP = int(os.environ.get("V2_ROW_CAP", "500000"))
EPOCHS = int(os.environ.get("V2_EPOCHS", "300"))
HOLDOUT = os.environ.get("V2_HOLDOUT", "livecodebench,mmlupro,mathvista_mini").split(",")
SEED = 7
_NUM = re.compile(r"-?\d+(?:\.\d+)?")
np.random.seed(SEED)


def main():
    import torch
    from sentence_transformers import SentenceTransformer
    from torch_measure.models import AmortizedIRT
    from torch_measure.fitting.mle import mle_fit

    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    manifest = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in manifest["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    print(f"[v2] audited={len(audited)}  holdout(LBO)={HOLDOUT}  row_cap={ROW_CAP}  epochs={EPOCHS}")

    # ---- registries ----------------------------------------------------- #
    bmeta, bench_domains, graded = {}, {}, set()
    for r in pq.read_table(hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")).to_pylist():
        bid = r["benchmark_id"]
        nums = [float(x) for x in _NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        lo, hi = (0.0, 1.0) if binary else (min(nums), max(nums))
        bmeta[bid] = {"name": r.get("name") or bid, "binary": binary, "lo": lo, "hi": hi,
                      "thr": 0.5 if binary else (lo + hi) / 2.0}
        raw_dom = r.get("domain")          # native list OR stringified list
        if isinstance(raw_dom, (list, tuple, np.ndarray)):
            doms = list(raw_dom)
        else:
            try:
                doms = list(ast.literal_eval(str(raw_dom) or "[]"))
            except (ValueError, SyntaxError):
                doms = []
        bench_domains[FL.norm_bench(bid)] = [FL.norm_text(d) for d in doms if d]
        bench_domains[FL.norm_bench(bmeta[bid]["name"])] = bench_domains[FL.norm_bench(bid)]
        if not binary:
            graded.add(FL.norm_bench(bid))

    # stable subject index over all registry subjects (all test subjects seen)
    subj_alias, subj_disp = {}, {}
    sid2idx, sid_order = {}, []
    srows = pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist()
    for r in srows:
        sid = r["subject_id"]
        if sid not in sid2idx:
            sid2idx[sid] = len(sid_order); sid_order.append(sid)
    for r in srows:
        idx = sid2idx[r["subject_id"]]
        dn = r.get("display_name") or r["subject_id"]
        cands = [dn, r.get("hub_repo")]
        try:
            cands += list(ast.literal_eval(r.get("raw_labels_seen") or "[]"))
        except (ValueError, SyntaxError):
            pass
        for c in cands:
            nc = FL.norm_text(c)
            if len(nc) >= 3:
                subj_alias.setdefault(nc, idx)
        if len(FL.norm_text(dn)) >= 4:
            subj_disp[FL.norm_text(dn)] = idx
    n_subjects = len(sid_order)

    items_content = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            items_content[iid] = c or ""

    # ---- stream responses, soft + binary labels ------------------------- #
    def labels(bid, raw):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        if v != v:
            return None
        m = bmeta.get(bid, {"binary": True, "lo": 0.0, "hi": 1.0, "thr": 0.5})
        if m["binary"]:
            soft = 1.0 if v >= 0.5 else 0.0
        else:
            soft = min(1.0, max(0.0, (v - m["lo"]) / (m["hi"] - m["lo"] + 1e-9)))
        return soft, (1 if v >= m["thr"] else 0)

    rows = []  # (sid, bkey, cond, item_id, soft, hard, is_holdout)
    per_b_cap = max(8000, ROW_CAP // max(1, len(audited)))
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        bkey = FL.norm_bench(bid)
        ho = bkey in {FL.norm_bench(h) for h in HOLDOUT}
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        cnt = 0
        for batch in pf.iter_batches(batch_size=65536, columns=cols):
            d = batch.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"], d["test_condition"],
                                            d["response"], d["item_id"]):
                if cnt >= per_b_cap:
                    break
                lab = labels(bid, rr)
                if lab is None or sid not in sid2idx or iid not in items_content:
                    continue
                if np.random.random() < 0.55:
                    rows.append((sid, bkey, FL.norm_cond(cc), iid, lab[0], lab[1], ho))
                    cnt += 1
            if cnt >= per_b_cap:
                break
        print(f"[v2]   {bid:<15} rows={cnt:<7} {'(HELD-OUT)' if ho else ''}")

    # ---- item index (item = item_id; text-only features) ---------------- #
    item_index, item_iid, item_bkey = {}, [], []
    for sid, bkey, cond, iid, *_ in rows:
        if iid not in item_index:
            item_index[iid] = len(item_iid)
            item_iid.append(iid); item_bkey.append(bkey)
    n_items = len(item_iid)
    print(f"[v2] subjects={n_subjects} items={n_items}")

    cache_f = os.path.join(CACHE, "item_emb.npz")
    emb_map = {}
    if os.path.exists(cache_f):
        z = np.load(cache_f, allow_pickle=True)
        emb_map = {i: v for i, v in zip(z["ids"], z["mat"])}
    todo = [i for i in item_iid if i not in emb_map]
    if todo:
        print(f"[v2] encoding {len(todo)} item texts with {ST_MODEL} (CPU, cached)...")
        st = SentenceTransformer(ST_MODEL, device="cpu")
        t0 = time.time(); B = 256
        for s in range(0, len(todo), B):
            chunk = todo[s:s + B]
            vecs = st.encode([items_content[i][:2000] for i in chunk],
                             normalize_embeddings=True, show_progress_bar=False, batch_size=B)
            for i, v in zip(chunk, vecs):
                emb_map[i] = np.asarray(v, dtype=np.float32)
            if s % (B * 40) == 0:
                print(f"[v2]   {s+len(chunk)}/{len(todo)}  {time.time()-t0:.0f}s")
        np.savez(cache_f, ids=np.array(list(emb_map), dtype=object),
                 mat=np.stack(list(emb_map.values())).astype(np.float32))
    text_dim = int(len(next(iter(emb_map.values()))))

    def prim_dom(bkey):                       # benchmark -> primary domain
        ds = bench_domains.get(bkey) or []
        return ds[0] if ds else "none"

    meta = {
        "pl": 2, "st_model": ST_MODEL, "text_dim": text_dim,
        "embedding_dim": text_dim,
        "bench_domains": bench_domains,
        "graded_benchmarks": sorted(graded),
        "subject_alias": subj_alias, "subject_display": subj_disp,
    }
    F = np.zeros((n_items, text_dim), dtype=np.float32)
    for iid, vi in item_index.items():
        F[vi] = FL.assemble_features(emb_map[iid], None, None, meta)

    def ihash(iid):
        return int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 100

    s_idx, i_idx, soft, hard, hold, ihold, rdom, rbk = [], [], [], [], [], [], [], []
    for sid, bkey, cond, iid, sf, hd, ho in rows:
        s_idx.append(sid2idx[sid]); i_idx.append(item_index[iid])
        soft.append(sf); hard.append(hd); hold.append(ho)
        ihold.append((not ho) and ihash(iid) < 15)        # unseen ITEM, seen bench
        rdom.append(prim_dom(bkey)); rbk.append(bkey)
    s_idx = np.array(s_idx); i_idx = np.array(i_idx)
    soft = np.array(soft, np.float32); hard = np.array(hard)
    hold = np.array(hold, bool); ihold = np.array(ihold, bool)
    rdom = np.array(rdom); rbk = np.array(rbk)
    tr = ~hold & ~ihold              # fit excludes BOTH cold regimes
    print(f"[v2] train rows={tr.sum():,}  LBO(whole-bench)={hold.sum():,}  "
          f"item-cold(seen-bench)={ihold.sum():,}  domains={sorted(set(rdom))}")

    # ---- fit AmortizedIRT (train rows only) ----------------------------- #
    model = AmortizedIRT(n_subjects, n_items, text_dim, hidden_dim=256,
                         n_layers=3, pl=2, dropout=0.1, device="cpu")
    model.set_embeddings(torch.tensor(F))

    def soft_bce(probs, observed):  # graded benchmarks -> soft targets in [0,1]
        p = probs.clamp(1e-6, 1.0 - 1e-6)
        return -(observed * torch.log(p) + (1 - observed) * torch.log(1 - p)).mean()

    t0 = time.time()
    mle_fit(model, torch.tensor(s_idx[tr]), torch.tensor(i_idx[tr]),
            torch.tensor(soft[tr]), max_epochs=EPOCHS, lr=2e-3,
            weight_decay=1e-4, verbose=True, loss_fn=soft_bce,
            convergence_tol=1e-8)
    print(f"[v2] fit done in {time.time()-t0:.0f}s ({EPOCHS} epochs)")
    model.eval()

    ability = model.ability.detach().cpu().numpy().astype(np.float64)
    W = []
    for m in model.item_net.net:
        if m.__class__.__name__ == "Linear":
            W.append((m.weight.detach().cpu().numpy().astype(np.float64),
                      m.bias.detach().cpu().numpy().astype(np.float64)))

    out = FL.mlp_forward(F, W)
    b_all, a_all, _ = FL.irt_params_from_out(out, 2)
    z_all = a_all[i_idx] * (ability[s_idx] - b_all[i_idx])
    p_raw = FL.sigmoid(z_all)

    def metrics(p, y):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
        y = np.asarray(y)
        ll = float(np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n1 == 0 or n0 == 0:
            return ll, float("nan")
        order = np.argsort(p, kind="mergesort")
        r = np.empty(len(p), float); r[order] = np.arange(1, len(p) + 1)
        sp = p[order]; i = 0
        while i < len(sp):                       # average ranks within ties
            j = i
            while j < len(sp) and sp[j] == sp[i]:
                j += 1
            if j - i > 1:
                r[order[i:j]] = (i + 1 + j) / 2.0
            i = j
        auc = (r[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0)
        return ll, float(auc)

    yh = hard
    tll, tauc = metrics(p_raw[tr], yh[tr])
    print(f"[v2] in-distribution (train) raw: loglik={tll:.4f} AUC={tauc:.4f}")

    # ---- train statistics for references + an in-script v1-equivalent --- #
    def _logit(x):
        x = min(max(float(x), 1e-4), 1 - 1e-4)
        return np.log(x / (1 - x))

    g_rate = float(soft[tr].mean())
    g_log = _logit(g_rate)
    subj_sum, subj_n = {}, {}
    for j, sv in zip(s_idx[tr], soft[tr]):
        subj_sum[j] = subj_sum.get(j, 0.0) + float(sv)
        subj_n[j] = subj_n.get(j, 0) + 1
    bk_sum, bk_n = {}, {}
    for bk, sv in zip(rbk[tr], soft[tr]):
        bk_sum[bk] = bk_sum.get(bk, 0.0) + float(sv)
        bk_n[bk] = bk_n.get(bk, 0) + 1
    subj_logit = {j: _logit((subj_sum[j] + 8 * g_rate) / (subj_n[j] + 8))
                  for j in subj_sum}
    bench_logit = {b: _logit((bk_sum[b] + 8 * g_rate) / (bk_n[b] + 8))
                   for b in bk_sum}

    def v1ish(idx):
        """v1's Rasch-style additive logit: subject + (benchmark - global).

        Benchmark term is available only when the benchmark was seen in
        training (regime B); under whole-benchmark cold-start (regime A) it
        is undefined -> 0 -> the model degrades to per-subject ability,
        which is exactly v1's known weakness this whole project is about.
        """
        out = np.empty(len(idx))
        for k, q in enumerate(idx):
            zz = subj_logit.get(s_idx[q], g_log)
            zz += bench_logit.get(rbk[q], g_log) - g_log
            out[k] = zz
        return np.clip(FL.sigmoid(out), 1e-3, 1 - 1e-3)

    def refs(idx):
        rg = np.full(len(idx), g_rate)
        rs = np.array([(subj_sum.get(j, 0.0) + g_rate) / (subj_n.get(j, 0) + 1)
                       for j in s_idx[idx]])
        return rg, rs

    # ---- calibrate on the REALISTIC regime (unseen items, seen benchmarks)
    # The hidden test slice is stratified over data categories that exist in
    # training, so it resembles Regime B far more than whole-benchmark cold
    # start. Calibrating on the LBO slice (T=4 etc.) wrecks Regime B; fit the
    # temperature / offsets / clip on a held-out item-cold split instead.
    IC = np.where(ihold)[0]; np.random.shuffle(IC)
    cal_ix, item_ix = IC[:len(IC) // 2], IC[len(IC) // 2:]   # disjoint B slices
    lbo_ix = np.where(hold)[0]                                # Regime A (report)

    best = (1.0, 1e-2, {}, -9.0)
    for T in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0):
        zc = z_all[cal_ix] / T
        off = {}
        for d in set(rdom[cal_ix]):
            mk = rdom[cal_ix] == d
            n = int(mk.sum())
            if n >= 50:
                lo = np.clip(yh[cal_ix][mk].mean(), .02, .98)
                hi = np.clip(FL.sigmoid(zc[mk]).mean(), .02, .98)
                raw = np.log(lo / (1 - lo)) - np.log(hi / (1 - hi))
                off[d] = float(n / (n + 50.0) * np.clip(raw, -1.5, 1.5))
        zc2 = z_all[cal_ix] / T + np.array([off.get(d, 0.0) for d in rdom[cal_ix]])
        for eps in (1e-3, 3e-3, 6e-3, 1e-2, 2e-2):
            ll, _ = metrics(np.clip(FL.sigmoid(zc2), eps, 1 - eps), yh[cal_ix])
            if ll > best[3]:
                best = (T, eps, off, ll)
    T, eps, off, _ = best

    def v2cal(idx):
        z = z_all[idx] / T + np.array([off.get(d, 0.0) for d in rdom[idx]])
        return np.clip(FL.sigmoid(z), eps, 1 - eps)

    print(f"\n[v2] calibration: T={T} eps={eps} "
          f"domain_offsets={ {k: round(v, 3) for k, v in off.items()} }")
    for title, idx in (("REGIME A — whole-benchmark cold-start (hardest; v1 collapses here)", lbo_ix),
                       ("REGIME B — unseen ITEMS, seen benchmarks (≈ v1 smoke split)", item_ix)):
        if len(idx) == 0:
            continue
        rg, rs = refs(idx)
        print(f"\n  {title}\n  predictor                                          loglik    AUC")
        print("  " + "-" * 62)
        for nm, p in (("reference: global majority", rg),
                      ("reference: per-subject mean", rs),
                      ("v1-equivalent (subject + benchmark, Rasch)", v1ish(idx)),
                      ("v2 amortized-IRT (raw)", np.clip(p_raw[idx], eps, 1 - eps)),
                      ("v2 amortized-IRT (calibrated)", v2cal(idx))):
            ll, au = metrics(p, yh[idx])
            print(f"  {nm:<48} {ll:>8.4f} {au:>6.4f}")
    print("\n  (v1 stdlib Rasch, its own smoke / item-hash split: -0.5607 / 0.778)\n")

    # ---- export submission_v2 artifacts --------------------------------- #
    subj_prior = np.full(n_subjects, g_rate, dtype=np.float32)
    for j in subj_sum:
        subj_prior[int(j)] = (subj_sum[j] + g_rate) / (subj_n[j] + 1)
    np.savez(os.path.join(SUB, "irt_params.npz"),
             ability=ability.astype(np.float32), n_linears=np.array(len(W)),
             subject_prior=subj_prior,
             **{f"W{k}": w.astype(np.float32) for k, (w, _) in enumerate(W)},
             **{f"b{k}": b.astype(np.float32) for k, (_, b) in enumerate(W)})
    meta["calib"] = {"T": T, "eps": eps, "domain_offset": off}
    meta["global_prior"] = g_rate
    with open(os.path.join(SUB, "irt_meta.json"), "w", encoding="utf-8") as fh:
        json.dump(meta, fh)
    sz = (os.path.getsize(os.path.join(SUB, "irt_params.npz"))
          + os.path.getsize(os.path.join(SUB, "irt_meta.json"))) / 1024
    print(f"[v2] exported submission_v2/ artifacts ({sz:.0f} KB)")


if __name__ == "__main__":
    sys.exit(main())
