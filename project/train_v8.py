# /// script
# requires-python = ">=3.10"
# dependencies = ["numpy","pyarrow","huggingface_hub","pyyaml"]
# ///
"""Train v8 = pure-stdlib MLP on signed-hashed features.

v8 is the MLP half of the reference's IRT+MLP ensemble (v7 implemented the IRT
half). Trained offline on raw individual responses. Features are signed
hashed-ngrams over (subject_text, item_text, benchmark, condition, bigrams,
subject_id, benchmark_id). Architecture: Linear(DIM=4096 -> H=128) -> ReLU ->
Linear(H -> 1). At inference the forward pass is reimplemented in pure Python
from base64-packed float32 weights -- preserving v1/v7's safe runtime profile
(no numpy/torch/network), which is the only profile known to run cleanly on
the Codabench sandbox.

Per-benchmark reservoir sampling (CAP) gives an equal-share training mix that
mirrors the platform's stratified eval (spec 2.1).

Usage:  uv run train_v8.py
"""
import base64
import hashlib
import json
import math
import os
import re
import struct
import sys
import time

import numpy as np
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfApi, hf_hub_download

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "aims-foundations/measurement-db"
OUT_DIR = os.path.join(HERE, "submission_v8")
OUT = os.path.join(OUT_DIR, "baseline_params.json")

# Architecture (per user-picked "Large" config in HANDOFF design loop).
DIM = 4096
H = 128

# Training.
CAP_PER_BENCH = 50_000      # reservoir-sample per benchmark for balanced mix
EPOCHS = 3
BATCH = 256
LR = 5e-2                   # Adam
WD = 1e-5                   # L2 weight decay on W1 only (hashing is the main regularizer)
SEED = 0

# Featurization caps (also enforced at inference -- bound runtime cost).
ITEM_CHARS = 3500
ITEM_TOKS = 400
SUBJ_CHARS = 200
SUBJ_TOKS = 30

_NUM = re.compile(r"-?\d+(?:\.\d+)?")
_NA = re.compile(r"[^a-z0-9]+")
_TOK = re.compile(r"[a-z0-9][a-z0-9_+./-]*")


def nrm(s):
    return "" if s is None else _NA.sub(" ", str(s).lower()).strip()


def nrm_keep(s):
    return " ".join(str(s or "").lower().split())


def h_signed(feat, dim):
    """Signed feature hashing: (idx, +/-1) from blake2b bits.

    The sign bit is taken from bit 33 of the 64-bit digest, which is
    independent of the idx (= digest mod dim) for any practical dim.
    """
    raw = int.from_bytes(
        hashlib.blake2b(feat.encode("utf-8", "ignore"), digest_size=8).digest(),
        "little",
    )
    idx = raw % dim
    sign = 1.0 if (raw >> 33) & 1 else -1.0
    return idx, sign


def feats_v8(subject_txt, item_txt, benchmark, condition,
             subject_id=None, benchmark_id=None):
    """Sparse signed feature dict. Returns {idx: value} on the unit sphere."""
    d = {}

    def add(name, v=1.0):
        idx, sgn = h_signed(name, DIM)
        d[idx] = d.get(idx, 0.0) + sgn * v

    add("bias")
    # benchmark / condition + their cross
    bn = nrm(benchmark)
    cn = nrm(condition) or "none"
    add("benchmark=" + nrm_keep(benchmark))
    add("benchmark_c=" + bn)
    add("cond=" + cn)
    add("bxc=" + bn + "_" + cn)
    if benchmark_id:
        add("bench_id=" + benchmark_id)

    # subject text tokens + bigrams
    subj_toks = _TOK.findall(nrm_keep(subject_txt)[:SUBJ_CHARS])[:SUBJ_TOKS]
    for t in subj_toks:
        add("subj=" + t)
    for a, b in zip(subj_toks, subj_toks[1:]):
        add("sbi=" + a + "_" + b, 0.7)
    # direct subject_id one-hot (canonical anchor for memorization)
    if subject_id:
        add("subj_id=" + subject_id)
        # subject_id x benchmark (per-subject ability on this benchmark)
        if benchmark_id:
            add("sid_x_bid=" + subject_id + "_" + benchmark_id, 0.8)

    # item text
    item_toks = _TOK.findall(nrm_keep(item_txt)[:ITEM_CHARS])[:ITEM_TOKS]
    add("len=%d" % min(12, len(item_toks) // 40))
    for t in item_toks:
        add("tok=" + t)
    for a, b in zip(item_toks, item_toks[1:]):
        add("bi=" + a + "_" + b, 0.7)

    # L2 normalize so per-example feature magnitude is fixed
    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return {i: v / s for i, v in d.items()}


def main():
    # ---- dataset registry ------------------------------------------------- #
    api = HfApi()
    files = set(api.list_repo_files(REPO, repo_type="dataset"))
    man = yaml.safe_load(
        open(hf_hub_download(REPO, "manifest.yaml", repo_type="dataset")))
    audited = sorted(d for d, m in man["datasets"].items()
                     if m.get("status") == "audited" and f"{d}.parquet" in files)
    print(f"[v8] audited benchmarks: {len(audited)}")

    bmeta = {}
    for r in pq.read_table(
            hf_hub_download(REPO, "benchmarks.parquet",
                            repo_type="dataset")).to_pylist():
        nums = [float(x) for x in _NUM.findall(
            str(r.get("response_scale") or ""))]
        binary = (str(r.get("response_type")).lower() == "binary"
                  or (nums and max(nums) <= 1) or not nums)
        bmeta[r["benchmark_id"]] = {
            "name": r.get("name") or r["benchmark_id"],
            "thr": 0.5 if binary else (min(nums) + max(nums)) / 2.0,
        }

    subj_disp = {}
    for r in pq.read_table(
            hf_hub_download(REPO, "subjects.parquet",
                            repo_type="dataset")).to_pylist():
        subj_disp[r["subject_id"]] = r.get("display_name") or r["subject_id"]
    print(f"[v8] subjects: {len(subj_disp)}")

    items = {}
    ip = pq.ParquetFile(
        hf_hub_download(REPO, "items.parquet", repo_type="dataset"))
    for b in ip.iter_batches(batch_size=65536, columns=["item_id", "content"]):
        d = b.to_pydict()
        for iid, c in zip(d["item_id"], d["content"]):
            items[iid] = c or ""
    print(f"[v8] items: {len(items)}")

    # ---- reservoir-sample per benchmark for balanced training mix --------- #
    rng = np.random.default_rng(SEED)
    pool = {}                   # bid -> list of (sid, bid, cc, iid, y)
    seen = {}
    cols = ["subject_id", "benchmark_id", "test_condition", "response", "item_id"]
    for bid in audited:
        thr = bmeta.get(bid, {"thr": 0.5})["thr"]
        pf = pq.ParquetFile(
            hf_hub_download(REPO, f"{bid}.parquet", repo_type="dataset"))
        lst = []
        n_local = 0
        for ba in pf.iter_batches(batch_size=131072, columns=cols):
            d = ba.to_pydict()
            for sid, bb, cc, rr, iid in zip(d["subject_id"], d["benchmark_id"],
                                            d["test_condition"], d["response"],
                                            d["item_id"]):
                try:
                    v = float(rr)
                except (TypeError, ValueError):
                    continue
                if v != v or sid not in subj_disp or iid not in items:
                    continue
                y = 1 if v >= thr else 0
                row = (sid, bb or bid, cc, iid, y)
                n_local += 1
                if len(lst) < CAP_PER_BENCH:
                    lst.append(row)
                else:
                    j = rng.integers(0, n_local)
                    if j < CAP_PER_BENCH:
                        lst[j] = row
        pool[bid] = lst
        seen[bid] = n_local
        print(f"[v8]   {bid:<18}  total={n_local:>9d}  sampled={len(lst):>6d}")

    all_rows = [r for bid in audited for r in pool[bid]]
    rng.shuffle(all_rows)
    print(f"[v8] training rows total: {len(all_rows):,}")

    # ---- init weights ----------------------------------------------------- #
    init_rng = np.random.default_rng(SEED + 1)
    W1 = init_rng.normal(0, math.sqrt(2.0 / DIM),
                         (H, DIM)).astype(np.float64)
    b1 = np.zeros(H, dtype=np.float64)
    W2 = init_rng.normal(0, math.sqrt(2.0 / H), H).astype(np.float64)
    b2 = 0.0
    # Adam state
    mW1 = np.zeros_like(W1); vW1 = np.zeros_like(W1)
    mb1 = np.zeros_like(b1); vb1 = np.zeros_like(b1)
    mW2 = np.zeros_like(W2); vW2 = np.zeros_like(W2)
    mb2 = 0.0; vb2 = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    def adam_step(p, m, v, g, step):
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * (g * g)
        mhat = m / (1 - beta1 ** step)
        vhat = v / (1 - beta2 ** step)
        return p - LR * mhat / (np.sqrt(vhat) + eps), m, v

    # ---- training loop ---------------------------------------------------- #
    step = 0
    t0 = time.time()
    loss_acc = 0.0
    loss_n = 0

    def build_X(feat_dicts):
        # Build the dense (BS, DIM) sparse-input matrix via fancy indexing.
        BS = len(feat_dicts)
        X = np.zeros((BS, DIM), dtype=np.float64)
        for k, fd in enumerate(feat_dicts):
            if not fd:
                continue
            idx = np.fromiter(fd.keys(), dtype=np.int32, count=len(fd))
            val = np.fromiter(fd.values(), dtype=np.float64, count=len(fd))
            X[k, idx] = val
        return X

    for epoch in range(EPOCHS):
        # re-shuffle each epoch
        rng.shuffle(all_rows)
        for batch_start in range(0, len(all_rows), BATCH):
            batch = all_rows[batch_start:batch_start + BATCH]
            BS = len(batch)
            if BS < 2:
                continue
            # featurize batch
            fds = []
            ys = np.empty(BS, dtype=np.float64)
            for k, (sid, bid, cc, iid, y) in enumerate(batch):
                fds.append(feats_v8(
                    subject_txt=subj_disp[sid],
                    item_txt=items[iid],
                    benchmark=bmeta.get(bid, {}).get("name", bid),
                    condition=cc,
                    subject_id=sid,
                    benchmark_id=bid,
                ))
                ys[k] = y

            X = build_X(fds)                    # (BS, DIM)
            # forward
            h = X @ W1.T + b1                   # (BS, H)
            relu_mask = h > 0
            h_act = h * relu_mask
            z = h_act @ W2 + b2                 # (BS,)
            # numerically stable BCE
            zc = np.clip(z, -30.0, 30.0)
            p = 1.0 / (1.0 + np.exp(-zc))
            loss = -float(
                (ys * np.log(p + 1e-12)
                 + (1 - ys) * np.log(1 - p + 1e-12)).mean())
            loss_acc += loss; loss_n += 1
            # backward
            dz = (p - ys) / BS                  # (BS,)
            dW2 = h_act.T @ dz                  # (H,)
            db2 = float(dz.sum())
            dh = (dz[:, None] * W2[None, :]) * relu_mask  # (BS, H)
            db1 = dh.sum(axis=0)                # (H,)
            dW1 = dh.T @ X                      # (H, DIM)
            # weight decay on W1
            dW1 += WD * W1
            # Adam updates
            step += 1
            W1, mW1, vW1 = adam_step(W1, mW1, vW1, dW1, step)
            b1, mb1, vb1 = adam_step(b1, mb1, vb1, db1, step)
            W2, mW2, vW2 = adam_step(W2, mW2, vW2, dW2, step)
            (b2_a, mb2_a, vb2_a) = adam_step(
                np.array([b2]), np.array([mb2]), np.array([vb2]),
                np.array([db2]), step)
            b2 = float(b2_a[0]); mb2 = float(mb2_a[0]); vb2 = float(vb2_a[0])

            if step % 200 == 0:
                rate = ((batch_start + BS)
                        + epoch * len(all_rows)) / max(1e-9, time.time() - t0)
                print(f"[v8] ep{epoch} step={step:>6}  "
                      f"loss={loss_acc / max(1, loss_n):.4f}  "
                      f"rate={rate:.0f}/s")
                loss_acc = 0.0; loss_n = 0

    print(f"[v8] training done in {time.time()-t0:.1f}s, steps={step}")

    # ---- pack weights as base64 float32 (transpose to DIM x H for fast col lookup at runtime) --- #
    W1_dh = W1.T.astype(np.float32)              # (DIM, H)
    b1_f = b1.astype(np.float32)
    W2_f = W2.astype(np.float32)

    def pack(arr):
        flat = np.ascontiguousarray(arr).flatten().astype(np.float32)
        return base64.b64encode(struct.pack(f"<{flat.size}f",
                                             *flat.tolist())).decode("ascii")

    # ---- merge with v7's params (so v8 can fall back / be ensembled) ------ #
    with open(os.path.join(HERE, "submission_v7", "baseline_params.json")) as fh:
        out = json.load(fh)
    out.pop("_display_sorted", None)
    out["v8_mlp"] = {
        "dim": DIM,
        "h": H,
        "item_chars": ITEM_CHARS,
        "item_toks": ITEM_TOKS,
        "subj_chars": SUBJ_CHARS,
        "subj_toks": SUBJ_TOKS,
        "W1_b64": pack(W1_dh),          # DIM*H float32, layout: [i*H + j]
        "b1_b64": pack(b1_f),           # H
        "W2_b64": pack(W2_f),           # H
        "b2": float(b2),
    }
    # Make subject_id and benchmark_id lookups work at inference.
    # subj_alias / benchmark_alias already exist from v1 (in `out`).
    # Add a subject_id -> display_name reverse map for any subject-text
    # features that prefer the canonical display string.
    out["subject_disp_by_id"] = subj_disp
    out["bench_name_by_id"] = {bid: m["name"] for bid, m in bmeta.items()}

    os.makedirs(OUT_DIR, exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    kb = os.path.getsize(OUT) / 1024.0
    print(f"[v8] wrote {OUT} ({kb:.0f} KB)")

    # ---- latency sanity check -------------------------------------------- #
    # Stand up the runtime forward on a handful of inputs to make sure the
    # pure-Python forward is fast enough for the platform.
    sys.path.insert(0, OUT_DIR)
    import importlib
    if "featurelib" in sys.modules:
        del sys.modules["featurelib"]
    if "model" in sys.modules:
        del sys.modules["model"]
    if os.path.exists(os.path.join(OUT_DIR, "model.py")):
        import model as v8model
        importlib.reload(v8model)
        rng_lat = np.random.default_rng(0)
        sample = rng_lat.choice(len(all_rows), size=min(1000, len(all_rows)),
                                replace=False)
        ins = []
        for k in sample:
            sid, bid, cc, iid, _ = all_rows[int(k)]
            ins.append({
                "subject_content": subj_disp[sid],
                "item_content": items[iid],
                "benchmark": bmeta.get(bid, {}).get("name", bid),
                "condition": cc or "none",
            })
            # provide subject_id / benchmark_id when the platform supplies them;
            # else the matchers in featurelib derive them from the strings.
        # warm caches
        _ = v8model.predict(ins[0])
        t = time.time()
        for x in ins:
            v8model.predict(x)
        dt = time.time() - t
        per = dt / len(ins) * 1000
        proj = per * 5000 / 1000
        print(f"[v8] runtime forward: {per:.2f} ms/call  "
              f"(projected {proj:.1f} s per 5000-call round)")
    else:
        print("[v8] (model.py not present yet; skipping latency check)")


if __name__ == "__main__":
    sys.exit(main())
