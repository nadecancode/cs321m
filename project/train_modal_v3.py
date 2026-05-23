"""Modal GPU trainer for v3 (amortized 2PL IRT + hybrid, numpy-only encoder).

One command produces the FINAL shippable submission_v3 artifact:
  * full public response matrix, GPU minibatch Adam, item-cold early-stop;
  * item features = the pure-numpy hashed-ngram encoder from
    submission_v3/featurelib_v3.py (mounted so train==test byte-identically);
  * in-container hybrid enrich: all-data v1 Rasch tables + blend weights
    selected on held-out cold slices (incl. pure corners => >= each component);
  * exports irt_params.npz + irt_meta.json into submission_v3/.

Deps profile of the SHIPPED zip == v1 (numpy/stdlib, no models.txt) — the
profile that already ran on the platform. Modal is used only for offline
training.

SETUP (once):  uvx modal setup        RUN:  uvx modal run train_modal_v3.py
Env: MODAL_GPU=A10G  V3_ROW_CAP=3000000  V3_EPOCHS=80
     V3_HOLDOUT=livecodebench,mmlupro,mathvista_mini
"""
import os

import modal

HERE = os.path.dirname(os.path.abspath(__file__))
SUB3 = os.path.join(HERE, "submission_v3")
GPU = os.environ.get("MODAL_GPU", "A10G")
ROW_CAP = int(os.environ.get("V3_ROW_CAP", "3000000"))
EPOCHS = int(os.environ.get("V3_EPOCHS", "80"))
HOLDOUT = os.environ.get("V3_HOLDOUT", "livecodebench,mmlupro,mathvista_mini")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("numpy==1.26.4", "torch==2.4.1", "pyarrow==17.0.0",
                 "huggingface_hub==0.24.6", "pyyaml==6.0.2")
    .add_local_dir(SUB3, remote_path="/root/sv3")
)
app = modal.App("predeval-train-v3")
hf_cache = modal.Volume.from_name("predeval-hf-cache", create_if_missing=True)


@app.function(image=image, gpu=GPU, timeout=3600, volumes={"/cache": hf_cache})
def train(row_cap: int, epochs: int, holdout_csv: str) -> dict:
    import ast, hashlib, io, json, re, sys, time
    import numpy as np
    import torch
    import torch.nn as nn
    import pyarrow.parquet as pq
    import yaml
    from huggingface_hub import HfApi, hf_hub_download

    os.environ["HF_HOME"] = "/cache/hf"
    sys.path.insert(0, "/root/sv3")
    import featurelib_v3 as FL                       # byte-identical to test

    REPO = "aims-foundations/measurement-db"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[v3] device={dev} feat_dim={FL.FEAT_DIM}")
    nrm = FL.norm_text
    ncond = lambda s: "none" if nrm(s) in ("", "none", "null", "nan", "na") else nrm(s)
    NUM = re.compile(r"-?\d+(?:\.\d+)?")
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
        nm = r.get("name") or bid
        bmeta[bid] = {"binary": binary, "lo": lo, "hi": hi,
                      "thr": .5 if binary else (lo + hi) / 2., "name": nm}
        rd = r.get("domain")
        doms = list(rd) if isinstance(rd, (list, tuple, np.ndarray)) else \
            (ast.literal_eval(str(rd)) if rd and str(rd).startswith("[") else [])
        bdom[nrm(bid)] = [nrm(x) for x in doms if x]
        bdom[nrm(nm)] = bdom[nrm(bid)]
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
        for cv in cands:
            if len(nrm(cv)) >= 3:
                subj_alias.setdefault(nrm(cv), idx)
        if len(nrm(dn)) >= 4:
            subj_disp[nrm(dn)] = idx
    n_subjects = len(sid_order)

    ic = {}
    ip = pq.ParquetFile(hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            ic[iid] = c or ""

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

    per = max(20000, row_cap // max(1, len(audited)))
    ih = lambda i: int(hashlib.md5(str(i).encode()).hexdigest(), 16) % 100
    rows = []
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        bk = nrm(bid); cold = bk in HOLD
        pf = pq.ParquetFile(hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        c = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"], d["item_id"]):
                if c >= per:
                    break
                L = lab(bid, rr)
                if L is None or sid not in sid2idx or iid not in ic:
                    continue
                rows.append((sid2idx[sid], bk, iid, L[0], L[1], cold,
                             (not cold) and ih(iid) < 15)); c += 1
            if c >= per:
                break
        print(f"[v3] {bid:<15} rows={c}{'  COLD' if cold else ''}")

    item_index, item_iid = {}, []
    for r in rows:
        if r[2] not in item_index:
            item_index[r[2]] = len(item_iid); item_iid.append(r[2])
    n_items = len(item_iid)
    t0 = time.time()
    F = np.zeros((n_items, FL.FEAT_DIM), dtype=np.float32)
    for k, iid in enumerate(item_iid):
        F[k] = FL.hash_features(ic[iid][:4000])
    print(f"[v3] hashed {n_items} items in {time.time()-t0:.0f}s  rows={len(rows)}")

    s_idx = np.array([r[0] for r in rows])
    i_idx = np.array([item_index[r[2]] for r in rows])
    soft = np.array([r[3] for r in rows], np.float32)
    hard = np.array([r[4] for r in rows], np.int64)
    hold = np.array([r[5] for r in rows], bool)
    ihold = np.array([r[6] for r in rows], bool)
    rbk = np.array([r[1] for r in rows])
    rdom = np.array([(bdom.get(b) or ["none"])[0] for b in rbk])
    tr = ~hold & ~ihold

    class ItemNet(nn.Module):
        def __init__(s, d):
            super().__init__()
            s.net = nn.Sequential(nn.Linear(d, 256), nn.ELU(), nn.Dropout(0.1),
                                  nn.Linear(256, 256), nn.ELU(), nn.Dropout(0.1),
                                  nn.Linear(256, 2))

        def forward(s, x):
            return s.net(x)

    ability = nn.Parameter(torch.randn(n_subjects, device=dev))
    inet = ItemNet(FL.FEAT_DIM).to(dev)
    opt = torch.optim.Adam([ability, *inet.parameters()], lr=2e-3, weight_decay=1e-4)
    Ft = torch.tensor(F, device=dev)
    St = torch.tensor(s_idx, device=dev)
    It = torch.tensor(i_idx, device=dev)
    Yt = torch.tensor(soft, device=dev)
    tr_ix = torch.tensor(np.where(tr)[0], device=dev)
    rng = np.random.default_rng(7)
    IC = np.where(ihold)[0]; rng.shuffle(IC)
    n3 = max(1, len(IC) // 3)
    es_ix, cal_ix, item_ix = IC[:n3], IC[n3:2 * n3], IC[2 * n3:]
    lbo_ix = np.where(hold)[0]
    val = torch.tensor(es_ix, device=dev)
    BS = 16384

    def loss_on(ix):
        p = inet(Ft[It[ix]])
        b = p[:, 0]; a = torch.exp(p[:, 1].clamp(-10, 10))
        pr = torch.sigmoid(a * (ability[St[ix]] - b)).clamp(1e-6, 1 - 1e-6)
        y = Yt[ix]
        return -(y * torch.log(pr) + (1 - y) * torch.log(1 - pr)).mean()

    best, bstate, bad, t0 = 1e9, None, 0, time.time()
    for ep in range(epochs):
        inet.train()
        perm = tr_ix[torch.randperm(len(tr_ix), device=dev)]
        for s in range(0, len(perm), BS):
            opt.zero_grad(); loss_on(perm[s:s + BS]).backward(); opt.step()
        inet.eval()
        with torch.no_grad():
            v = float(loss_on(val))
        if v < best - 1e-4:
            best, bad = v, 0
            bstate = ({k: t.detach().cpu().clone() for k, t in inet.state_dict().items()},
                      ability.detach().cpu().clone())
        else:
            bad += 1
        if ep % 5 == 0 or ep == epochs - 1:
            print(f"[v3] epoch {ep:>3} val_nll={v:.4f} best={best:.4f} {time.time()-t0:.0f}s")
        if bad >= 12:
            print(f"[v3] early stop @ {ep}"); break
    if bstate:
        inet.load_state_dict(bstate[0])
        ability = nn.Parameter(bstate[1].to(dev))
    inet.eval()

    abl = ability.detach().cpu().numpy().astype(np.float64)
    W = [(m.weight.detach().cpu().numpy().astype(np.float64),
          m.bias.detach().cpu().numpy().astype(np.float64))
         for m in inet.net if m.__class__.__name__ == "Linear"]
    out = FL.mlp_forward(F, W)
    b_all, a_all, _ = FL.irt_params_from_out(out, 2)
    sig = FL.sigmoid
    z_all = a_all[i_idx] * (abl[s_idx] - b_all[i_idx])

    def mets(p, y):
        p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6); y = np.asarray(y)
        ll = float(np.mean(np.where(y == 1, np.log(p), np.log(1 - p))))
        n1, n0 = int((y == 1).sum()), int((y == 0).sum())
        if n1 == 0 or n0 == 0:
            return ll, float("nan")
        o = np.argsort(p, kind="mergesort"); r = np.empty(len(p)); r[o] = np.arange(1, len(p) + 1)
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

    def lg(x):
        x = min(max(float(x), 1e-4), 1 - 1e-4)
        return np.log(x / (1 - x))

    # all-data v1 tables (shipped) + train-only tables (weight tuning)
    def tables(mask):
        gk = float(soft[mask].sum()); gn = int(mask.sum())
        gg = (gk + 1) / (gn + 2)
        sN = np.zeros(n_subjects); sK = np.zeros(n_subjects)
        for j, vv in zip(s_idx[mask], soft[mask]):
            sN[j] += 1; sK[j] += vv
        bN, bK = {}, {}
        for b2, vv in zip(rbk[mask], soft[mask]):
            bN[b2] = bN.get(b2, 0) + 1; bK[b2] = bK.get(b2, 0.) + vv
        sl = np.full(n_subjects, lg(gg))
        for i in range(n_subjects):
            if sN[i] > 0:
                sl[i] = lg((sK[i] + 8 * gg) / (sN[i] + 8))
        bl = {b2: lg((bK[b2] + 8 * gg) / (bN[b2] + 8)) for b2 in bN}
        for bid, m in bmeta.items():
            k = nrm(bid)
            if k in bl:
                bl[nrm(m["name"])] = bl[k]
        return gg, lg(gg), sl, bl

    g_tr, glog_tr, sl_tr, bl_tr = tables(tr)        # train-only -> weight tuning
    allm = np.ones(len(rows), bool)                 # ALL rows -> SHIPPED tables
    gA, glogA, slA, blA = tables(allm)              # incl. the 3 validation-
    subj_prior = np.full(n_subjects, gA, np.float32)  # holdout benchmarks, which
    for i in range(n_subjects):                       # are public & known at
        c = s_idx == i                                # competition time
        if c.any():
            subj_prior[i] = (soft[c].sum() + gA) / (c.sum() + 1)

    Zs = sl_tr[s_idx]
    Zb = np.array([(bl_tr[b] - glog_tr) if b in bl_tr else 0.0 for b in rbk])
    domoff_cols = sorted(set(rdom))

    grid = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25]
    EPS = [1e-3, 3e-3, 6e-3, 1e-2, 2e-2]

    # IRT-only calibration (T, eps, per-domain) tuned on realistic cal slice
    bestc = (1.0, 1e-2, {}, -9e9)
    for T in (0.5, 0.7, 0.85, 1.0, 1.15, 1.3, 1.6, 2.0, 2.5, 3.0, 4.0):
        zc = z_all[cal_ix] / T
        off = {}
        for d in set(rdom[cal_ix]):
            mk = rdom[cal_ix] == d; n = int(mk.sum())
            if n >= 50:
                lo = np.clip(yh[cal_ix][mk].mean(), .02, .98)
                hi = np.clip(sig(zc[mk]).mean(), .02, .98)
                off[d] = float(n / (n + 50.) * np.clip(lg(lo) - lg(hi), -1.5, 1.5))
        z2 = z_all[cal_ix] / T + np.array([off.get(d, 0.) for d in rdom[cal_ix]])
        for e in EPS:
            ll, _ = mets(np.clip(sig(z2), e, 1 - e), yh[cal_ix])
            if ll > bestc[3]:
                bestc = (T, e, off, ll)
    T, _, off, _ = bestc

    def base(ix):
        return z_all[ix] / T + np.array([off.get(d, 0.) for d in rdom[ix]])

    def hyb(ws, wb, wi, ix):
        return ws * Zs[ix] + wb * Zb[ix] + wi * base(ix)

    def tune(mask):
        r = np.where(mask)[0]; rng.shuffle(r)
        cut = max(1, len(r) // 2); cal, ev = r[:cut], r[cut:]
        gb = (1., 0., 0., 1e-2, 9e9)
        for ws in grid:
            for wb in grid:
                for wi in grid:
                    zz = hyb(ws, wb, wi, cal)
                    for e in EPS:
                        Lc = -mets(np.clip(sig(zz), e, 1 - e), yh[cal])[0]
                        if Lc < gb[4]:
                            gb = (ws, wb, wi, e, Lc)
        cands = [gb[:4], (1., 0., 0., 1e-2), (1., 1., 0., 1e-2), (0., 0., 1., 2e-2)]
        bb = None
        for ws, wb, wi, e in cands:
            Lv = mets(np.clip(sig(hyb(ws, wb, wi, ev)), e, 1 - e), yh[ev])[0]
            if bb is None or Lv > bb[4]:
                bb = (ws, wb, wi, e, Lv)
        return bb

    ws_k, wb_k, wi_k, e_k, _ = tune(ihold)
    ws_u, wb_u, wi_u, e_u, _ = tune(hold)
    eps = float(np.mean([e_k, e_u]))

    rep = [f"[v3] T={T} eps={eps} domain_offsets={ {k: round(v,3) for k,v in off.items()} }",
           f"[v3] B weights ws={ws_k} wb={wb_k} wi={wi_k} | A ws={ws_u} wb={wb_u} wi={wi_u}"]
    tll, ta = mets(sig(z_all[tr]), yh[tr])
    rep.append(f"[v3] in-distribution(train) raw loglik={tll:.4f} AUC={ta:.4f}")
    for nm2, ix, w in (("REGIME B (realistic)", item_ix, (ws_k, wb_k, wi_k)),
                       ("REGIME A (unseen bench)", lbo_ix, (ws_u, wb_u, wi_u))):
        if len(ix) == 0:
            continue
        rs = np.clip(sig(Zs[ix]), eps, 1 - eps)
        rv = np.clip(sig(Zs[ix] + Zb[ix]), eps, 1 - eps)
        ri = np.clip(sig(base(ix)), eps, 1 - eps)
        rh = np.clip(sig(hyb(*w, ix)), eps, 1 - eps)
        rep.append(f"  {nm2:<24} subj={mets(rs,yh[ix])[0]:.4f} v1={mets(rv,yh[ix])[0]:.4f} "
                   f"IRT={mets(ri,yh[ix])[0]:.4f} HYBRID={mets(rh,yh[ix])[0]:.4f}")
    report = "\n".join(rep)
    print(report)

    buf = io.BytesIO()
    np.savez(buf, ability=abl.astype(np.float32), n_linears=np.array(len(W)),
             subject_prior=subj_prior, subject_logit=slA.astype(np.float32),
             **{f"W{k}": w.astype(np.float32) for k, (w, _) in enumerate(W)},
             **{f"b{k}": bb2.astype(np.float32) for k, (_, bb2) in enumerate(W)})
    meta = {"pl": 2, "embedding_dim": FL.FEAT_DIM, "bench_domains": bdom,
            "graded_benchmarks": sorted(graded), "subject_alias": subj_alias,
            "subject_display": subj_disp, "global_prior": gA,
            "v1": {"g_log": glogA, "bench_logit": blA},
            "calib": {"T": T, "eps": eps, "domain_offset": off,
                      "hybrid": {"ws_k": ws_k, "wb_k": wb_k, "wi_k": wi_k,
                                 "ws_u": ws_u, "wb_u": wb_u, "wi_u": wi_u}}}
    hf_cache.commit()
    return {"npz": buf.getvalue(), "meta": json.dumps(meta), "report": report}


@app.local_entrypoint()
def main():
    print(f"[local] Modal v3 train on {GPU} (rows={ROW_CAP} epochs={EPOCHS} "
          f"holdout={HOLDOUT})")
    r = train.remote(ROW_CAP, EPOCHS, HOLDOUT)
    with open(os.path.join(SUB3, "irt_params.npz"), "wb") as f:
        f.write(r["npz"])
    with open(os.path.join(SUB3, "irt_meta.json"), "w", encoding="utf-8") as f:
        f.write(r["meta"])
    print("\n" + r["report"] + "\n[local] wrote submission_v3/ artifacts")
