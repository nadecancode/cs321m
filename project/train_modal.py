"""Modal GPU trainer for v2 (amortized 2PL IRT) — fixes the CPU underfit.

Why GPU/Modal: CPU runs were capped on data, used full-batch optimization,
and underfit (train AUC ~0.74, fit stopped in seconds). This runs on a single
GPU with: GPU item-text encoding, the FULL public response matrix, proper
minibatch Adam, many steps, and early-stopping on a held-out cold split. It
exports the SAME artifact format as train_v2.py, so submission_v2/ is updated
in place and the rest of the pipeline (model.py / labeling.py) is unchanged.

Cost: defaults to one A10G (~$1.10/hr). A typical run is ~15-35 min => well
under $1, a tiny fraction of the $500 credit. Tune with env vars.

ONE-TIME SETUP (you must do this — interactive browser auth):
    !  uvx modal setup

RUN:
    uvx modal run train_modal.py
Env knobs (optional): MODAL_GPU=A10G  V2_ROW_CAP=3000000  V2_EPOCHS=40
    V2_HOLDOUT=livecodebench,mmlupro,mathvista_mini  V2_ENCODER=...

Outputs are written back to ./submission_v2/{irt_params.npz,irt_meta.json}
and the leave-benchmarks-out validation table is printed locally.
"""
import os

import modal

GPU = os.environ.get("MODAL_GPU", "A10G")
ROW_CAP = int(os.environ.get("V2_ROW_CAP", "3000000"))
EPOCHS = int(os.environ.get("V2_EPOCHS", "80"))
HOLDOUT = os.environ.get("V2_HOLDOUT", "livecodebench,mmlupro,mathvista_mini")
ENCODER = os.environ.get("V2_ENCODER", "sentence-transformers/all-MiniLM-L6-v2")

# Pinned, mutually-compatible set => no pip backtracking, no torch_measure
# (its pandas/pyro/tabpfn/matplotlib deps caused resolver hell and aren't
# needed: AmortizedIRT is just an ability parameter + a 3-layer MLP, inlined
# below to byte-match submission_v2/featurelib_v2.py's numpy forward).
image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "numpy==1.26.4",
        "torch==2.4.1",
        "transformers==4.44.2",
        "tokenizers==0.19.1",
        "sentence-transformers==3.0.1",
        "huggingface_hub==0.24.6",
        "pyarrow==17.0.0",
        "pyyaml==6.0.2",
    )
)
app = modal.App("predeval-train")
hf_cache = modal.Volume.from_name("predeval-hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=3600,
               volumes={"/cache": hf_cache})
def train(row_cap: int, epochs: int, holdout_csv: str, encoder: str) -> dict:
    import ast, hashlib, json, re, time
    import numpy as np
    import torch
    import torch.nn as nn
    import pyarrow.parquet as pq
    import yaml
    from huggingface_hub import HfApi, hf_hub_download
    from sentence_transformers import SentenceTransformer

    class ItemNet(nn.Module):                 # == featurelib_v2 numpy forward
        def __init__(self, d_in, hidden=256, drop=0.1):
            super().__init__()
            self.net = nn.Sequential(
                nn.Linear(d_in, hidden), nn.ELU(), nn.Dropout(drop),
                nn.Linear(hidden, hidden), nn.ELU(), nn.Dropout(drop),
                nn.Linear(hidden, 2))          # -> (difficulty b, log a)

        def forward(self, x):
            return self.net(x)

    class AmortizedIRT(nn.Module):            # 2PL: P = sigmoid(a*(theta-b))
        def __init__(self, n_subjects, n_items, embedding_dim, hidden_dim=256,
                     n_layers=3, pl=2, dropout=0.1, device="cpu"):
            super().__init__()
            self.ability = nn.Parameter(torch.randn(n_subjects, device=device))
            self.item_net = ItemNet(embedding_dim, hidden_dim, dropout).to(device)

    os.environ["HF_HOME"] = "/cache/hf"
    REPO = "aims-foundations/measurement-db"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[modal] device={dev} gpu={torch.cuda.get_device_name(0) if dev=='cuda' else 'none'}")
    NA = re.compile(r"[^a-z0-9]+"); NUM = re.compile(r"-?\d+(?:\.\d+)?")
    nrm = lambda s: "" if s is None else NA.sub(" ", str(s).lower()).strip()
    ncond = lambda s: "none" if nrm(s) in ("", "none", "null", "nan", "na") else nrm(s)
    HOLD = {nrm(h) for h in holdout_csv.split(",")}

    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)

    bmeta, bdom, graded = {}, {}, set()
    for r in pq.read_table(hf_hub_download(REPO, "benchmarks.parquet", repo_type="dataset")).to_pylist():
        bid = r["benchmark_id"]
        nums = [float(x) for x in NUM.findall(str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        lo, hi = (0., 1.) if binary else (min(nums), max(nums))
        bmeta[bid] = {"binary": binary, "lo": lo, "hi": hi,
                      "thr": .5 if binary else (lo + hi) / 2., "name": r.get("name") or bid}
        rd = r.get("domain")
        doms = list(rd) if isinstance(rd, (list, tuple, np.ndarray)) else \
            (ast.literal_eval(str(rd)) if rd and str(rd).startswith("[") else [])
        bdom[nrm(bid)] = [nrm(d) for d in doms if d]
        bdom[nrm(bmeta[bid]["name"])] = bdom[nrm(bid)]
        if not binary:
            graded.add(nrm(bid))

    subj_alias, subj_disp, sid2idx, sid_order = {}, {}, {}, []
    for r in pq.read_table(hf_hub_download(REPO, "subjects.parquet", repo_type="dataset")).to_pylist():
        sid = r["subject_id"]
        if sid not in sid2idx:
            sid2idx[sid] = len(sid_order); sid_order.append(sid)
        idx = sid2idx[sid]
        dn = r.get("display_name") or sid
        cands = [dn, r.get("hub_repo")]
        try:
            cands += list(ast.literal_eval(r.get("raw_labels_seen") or "[]"))
        except (ValueError, SyntaxError):
            pass
        for c in cands:
            if len(nrm(c)) >= 3:
                subj_alias.setdefault(nrm(c), idx)
        if len(nrm(dn)) >= 4:
            subj_disp[nrm(dn)] = idx
    n_subjects = len(sid_order)

    icontent = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            icontent[iid] = c or ""

    def lab(bid, raw):
        try:
            v = float(raw)
        except (TypeError, ValueError):
            return None
        if v != v:
            return None
        m = bmeta.get(bid, {"binary": True, "lo": 0., "hi": 1., "thr": .5})
        soft = (1. if v >= .5 else 0.) if m["binary"] else \
            min(1., max(0., (v - m["lo"]) / (m["hi"] - m["lo"] + 1e-9)))
        return soft, (1 if v >= m["thr"] else 0)

    rng = np.random.default_rng(7)
    rows = []
    per_cap = max(20000, row_cap // max(1, len(audited)))
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        bk = nrm(bid); ho = bk in HOLD
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        cnt = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"], d["item_id"]):
                if cnt >= per_cap:
                    break
                L = lab(bid, rr)
                if L is None or sid not in sid2idx or iid not in icontent:
                    continue
                rows.append((sid, bk, ncond(cc), iid, L[0], L[1], ho)); cnt += 1
            if cnt >= per_cap:
                break
        print(f"[modal] {bid:<15} rows={cnt}{'  (HELD-OUT)' if ho else ''}")

    item_index, item_iid = {}, []
    for _, _, _, iid, *_ in rows:
        if iid not in item_index:
            item_index[iid] = len(item_iid); item_iid.append(iid)
    n_items = len(item_iid)
    print(f"[modal] subjects={n_subjects} items={n_items} rows={len(rows)}")

    enc = SentenceTransformer(encoder, device=dev)
    t0 = time.time()
    embs = enc.encode([icontent[i][:2000] for i in item_iid], batch_size=512,
                       normalize_embeddings=True, show_progress_bar=False,
                       convert_to_numpy=True)
    text_dim = int(embs.shape[1])
    print(f"[modal] encoded {n_items} items dim={text_dim} in {time.time()-t0:.0f}s")
    F = np.ascontiguousarray(embs, dtype=np.float32)

    pdom = lambda bk: (bdom.get(bk) or ["none"])[0]
    ih = lambda iid: int(hashlib.md5(str(iid).encode()).hexdigest(), 16) % 100
    s_idx = np.array([sid2idx[r[0]] for r in rows])
    i_idx = np.array([item_index[r[3]] for r in rows])
    soft = np.array([r[4] for r in rows], np.float32)
    hard = np.array([r[5] for r in rows], np.int64)
    hold = np.array([r[6] for r in rows], bool)
    ihold = np.array([(not r[6]) and ih(r[3]) < 15 for r in rows], bool)
    rdom = np.array([pdom(r[1]) for r in rows])
    rbk = np.array([r[1] for r in rows])
    tr = ~hold & ~ihold
    print(f"[modal] train={tr.sum()} LBO={hold.sum()} item-cold={ihold.sum()}")

    # ---- minibatch training with cold early-stopping -------------------- #
    model = AmortizedIRT(n_subjects, n_items, text_dim, hidden_dim=256,
                         n_layers=3, pl=2, dropout=0.1, device=dev).to(dev)
    Ft = torch.tensor(F, device=dev)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)
    St = torch.tensor(s_idx, device=dev)
    It = torch.tensor(i_idx, device=dev)
    Yt = torch.tensor(soft, device=dev)
    tr_ix = torch.tensor(np.where(tr)[0], device=dev)
    # Early-stop on a held-out ITEM-cold slice (same benchmarks, unseen items).
    # That metric IMPROVES as the item-net fits, so it gives a real stopping
    # signal — unlike whole-benchmark-cold, which the text model cannot track
    # and which froze the earlier run at epoch 8. Whole-benchmark-cold is kept
    # only for the Regime-A robustness *report*.
    IC = np.where(ihold)[0]; rng.shuffle(IC)
    n3 = max(1, len(IC) // 3)
    es_ix, cal_ix, item_ix = IC[:n3], IC[n3:2 * n3], IC[2 * n3:]
    lbo_ix = np.where(hold)[0]
    val = torch.tensor(es_ix, device=dev)
    BS = 16384

    def item_params(idx_t):
        p = model.item_net(Ft[idx_t])
        return p[:, 0], torch.exp(p[:, 1].clamp(-10, 10))

    def loss_on(ix):
        b, a = item_params(It[ix])
        z = a * (model.ability[St[ix]] - b)
        p = torch.sigmoid(z).clamp(1e-6, 1 - 1e-6)
        y = Yt[ix]
        return -(y * torch.log(p) + (1 - y) * torch.log(1 - p)).mean()

    best, best_state, t0 = 1e9, None, time.time()
    for ep in range(epochs):
        model.train()
        perm = tr_ix[torch.randperm(len(tr_ix), device=dev)]
        for s in range(0, len(perm), BS):
            opt.zero_grad()
            loss_on(perm[s:s + BS]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            v = float(loss_on(val))
        if v < best - 1e-4:
            best, best_state = v, {k: t.detach().cpu().clone()
                                   for k, t in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"[modal] epoch {ep:>3} val_nll={v:.4f} best={best:.4f} "
                  f"{time.time()-t0:.0f}s")
        if bad >= 12:
            print(f"[modal] early stop @ epoch {ep}")
            break
    if best_state:
        model.load_state_dict(best_state)
    model.eval()

    ability = model.ability.detach().cpu().numpy().astype(np.float64)
    W = []
    for m in model.item_net.net:
        if m.__class__.__name__ == "Linear":
            W.append((m.weight.detach().cpu().numpy().astype(np.float64),
                      m.bias.detach().cpu().numpy().astype(np.float64)))

    def elu(x):
        return np.where(x > 0, x, np.expm1(np.minimum(x, 0.)))

    def fwd(feat):
        x = feat.astype(np.float64)
        for k, (w, bb) in enumerate(W):
            x = x @ w.T + bb
            if k < len(W) - 1:
                x = elu(x)
        return x

    out = fwd(F)
    b_all = out[:, 0]; a_all = np.exp(np.clip(out[:, 1], -10, 10))
    sig = lambda z: 1. / (1. + np.exp(-np.clip(z, -60, 60)))
    z_all = a_all[i_idx] * (ability[s_idx] - b_all[i_idx])
    p_raw = sig(z_all)

    def mets(p, y):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y)
        ll = float(np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n1 == 0 or n0 == 0:
            return ll, float("nan")
        o = np.argsort(p, kind="mergesort")
        r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
        sp = p[o]; i = 0
        while i < len(sp):
            j = i
            while j < len(sp) and sp[j] == sp[i]:
                j += 1
            if j - i > 1:
                r[o[i:j]] = (i + 1 + j) / 2.
            i = j
        return ll, float((r[y == 1].sum() - n1 * (n1 + 1) / 2.) / (n1 * n0))

    yh = hard

    def _lg(x):
        x = min(max(float(x), 1e-4), 1 - 1e-4)
        return np.log(x / (1 - x))

    g = float(soft[tr].mean()); gl = _lg(g)
    ss, sn, bs_, bn = {}, {}, {}, {}
    for j, v in zip(s_idx[tr], soft[tr]):
        ss[j] = ss.get(j, 0.) + float(v); sn[j] = sn.get(j, 0) + 1
    for bk2, v in zip(rbk[tr], soft[tr]):
        bs_[bk2] = bs_.get(bk2, 0.) + float(v); bn[bk2] = bn.get(bk2, 0) + 1
    sL = {j: _lg((ss[j] + 8 * g) / (sn[j] + 8)) for j in ss}
    bL = {b: _lg((bs_[b] + 8 * g) / (bn[b] + 8)) for b in bs_}

    def v1ish(ix):
        return np.clip(sig(np.array([sL.get(s_idx[q], gl)
                       + bL.get(rbk[q], gl) - gl for q in ix])), 1e-3, 1 - 1e-3)

    def refs(ix):
        return (np.full(len(ix), g),
                np.array([(ss.get(j, 0.) + g) / (sn.get(j, 0) + 1) for j in s_idx[ix]]))

    bestc = (1., 1e-2, {}, -9.)
    for T in (.5, .7, .85, 1, 1.15, 1.3, 1.6, 2, 2.5, 3, 4):
        zc = z_all[cal_ix] / T
        off = {}
        for d in set(rdom[cal_ix]):
            mk = rdom[cal_ix] == d; n = int(mk.sum())
            if n >= 50:
                lo = np.clip(yh[cal_ix][mk].mean(), .02, .98)
                hi = np.clip(sig(zc[mk]).mean(), .02, .98)
                off[d] = float(n / (n + 50.) * np.clip(_lg(lo) - _lg(hi), -1.5, 1.5))
        z2 = z_all[cal_ix] / T + np.array([off.get(d, 0.) for d in rdom[cal_ix]])
        for eps in (1e-3, 3e-3, 6e-3, 1e-2, 2e-2):
            ll, _ = mets(np.clip(sig(z2), eps, 1 - eps), yh[cal_ix])
            if ll > bestc[3]:
                bestc = (T, eps, off, ll)
    T, eps, off, _ = bestc

    def v2c(ix):
        z = z_all[ix] / T + np.array([off.get(d, 0.) for d in rdom[ix]])
        return np.clip(sig(z), eps, 1 - eps)

    lines = [f"[modal] encoder={encoder} device={dev} epochs_run<= {epochs}",
             f"[modal] calibration T={T} eps={eps} "
             f"domain_offsets={ {k: round(v,3) for k,v in off.items()} }"]
    tll, ta = mets(p_raw[tr], yh[tr])
    lines.append(f"[modal] in-distribution(train) raw loglik={tll:.4f} AUC={ta:.4f}")
    for title, ix in (("REGIME A whole-benchmark cold-start (v1 collapses)", lbo_ix),
                      ("REGIME B unseen items, seen benchmarks (~v1 split)", item_ix)):
        if len(ix) == 0:
            continue
        rg, rs = refs(ix)
        lines.append(f"\n  {title}\n  predictor                                      loglik    AUC\n  " + "-" * 58)
        for nm, p in (("global majority", rg), ("per-subject mean", rs),
                      ("v1-equivalent (subject+benchmark Rasch)", v1ish(ix)),
                      ("v2 amortized-IRT raw", np.clip(p_raw[ix], eps, 1 - eps)),
                      ("v2 amortized-IRT calibrated", v2c(ix))):
            ll, au = mets(p, yh[ix])
            lines.append(f"  {nm:<44} {ll:>8.4f} {au:>6.4f}")
    report = "\n".join(lines)
    print(report)

    import io
    subj_prior = np.full(n_subjects, g, dtype=np.float32)
    for j in ss:
        subj_prior[int(j)] = (ss[j] + g) / (sn[j] + 1)
    buf = io.BytesIO()
    np.savez(buf, ability=ability.astype(np.float32), n_linears=np.array(len(W)),
             subject_prior=subj_prior,
             **{f"W{k}": w.astype(np.float32) for k, (w, _) in enumerate(W)},
             **{f"b{k}": b.astype(np.float32) for k, (_, b) in enumerate(W)})
    meta = {"pl": 2, "st_model": encoder, "text_dim": text_dim,
            "embedding_dim": text_dim, "bench_domains": bdom,
            "graded_benchmarks": sorted(graded), "subject_alias": subj_alias,
            "subject_display": subj_disp, "global_prior": g,
            "calib": {"T": T, "eps": eps, "domain_offset": off}}
    hf_cache.commit()
    return {"npz": buf.getvalue(), "meta": json.dumps(meta), "report": report}


@app.local_entrypoint()
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    sub = os.path.join(here, "submission_v2")
    print(f"[local] launching Modal train on {GPU} "
          f"(row_cap={ROW_CAP} epochs={EPOCHS} holdout={HOLDOUT})")
    r = train.remote(ROW_CAP, EPOCHS, HOLDOUT, ENCODER)
    with open(os.path.join(sub, "irt_params.npz"), "wb") as f:
        f.write(r["npz"])
    with open(os.path.join(sub, "irt_meta.json"), "w", encoding="utf-8") as f:
        f.write(r["meta"])
    print("\n" + r["report"])
    print(f"\n[local] wrote submission_v2/irt_params.npz + irt_meta.json")
