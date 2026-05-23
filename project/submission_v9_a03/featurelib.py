"""Shared, dependency-free feature logic for v8 (and v9 ensemble).

v8 adds an offline-trained MLP on signed-hashed features over (subject_text,
item_text, benchmark, condition, bigrams, subject_id, benchmark_id), with a
pure-Python forward pass from base64-packed float32 weights. The structured
EB-Rasch terms from v1 are kept available for v9's logit-space ensemble.

This module is intentionally pure-stdlib (no numpy/torch/network) so it runs
unchanged inside the network-isolated Codabench sandbox.
"""

import base64
import hashlib
import json
import math
import os
import re
import struct

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_TOK = re.compile(r"[a-z0-9][a-z0-9_+./-]*")
_CACHE = {}


# --------------------------------------------------------------------------- #
# numeric helpers
# --------------------------------------------------------------------------- #
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


# --------------------------------------------------------------------------- #
# text normalization
# --------------------------------------------------------------------------- #
def norm_text(s):
    return "" if s is None else _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_keep(s):
    return " ".join(str(s or "").lower().split())


def norm_cond(s):
    t = norm_text(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def norm_bench(s):
    return norm_text(s)


# --------------------------------------------------------------------------- #
# param loading
# --------------------------------------------------------------------------- #
def load_params(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baseline_params.json")
    if path in _CACHE:
        return _CACHE[path]
    with open(path, "r", encoding="utf-8") as fh:
        params = json.load(fh)
    params["_display_sorted"] = sorted(
        params.get("subject_display", {}).items(),
        key=lambda kv: len(kv[0]), reverse=True,
    )
    # Hydrate v8 MLP weights once.
    mlp = params.get("v8_mlp")
    if mlp is not None and "_v8_runtime" not in params:
        dim = int(mlp["dim"]); h = int(mlp["h"])
        w1_flat = struct.unpack(
            f"<{dim * h}f", base64.b64decode(mlp["W1_b64"]))
        b1 = list(struct.unpack(f"<{h}f", base64.b64decode(mlp["b1_b64"])))
        w2 = list(struct.unpack(f"<{h}f", base64.b64decode(mlp["W2_b64"])))
        # Slice W1 into DIM column tuples once -- column-lookup is the hot
        # path of the forward.
        w1_cols = [w1_flat[i * h:(i + 1) * h] for i in range(dim)]
        params["_v8_runtime"] = {
            "dim": dim, "h": h,
            "W1_cols": w1_cols,
            "b1": b1, "W2": w2, "b2": float(mlp["b2"]),
            "item_chars": int(mlp.get("item_chars", 3500)),
            "item_toks": int(mlp.get("item_toks", 400)),
            "subj_chars": int(mlp.get("subj_chars", 200)),
            "subj_toks": int(mlp.get("subj_toks", 30)),
        }
    _CACHE[path] = params
    return params


# --------------------------------------------------------------------------- #
# subject / benchmark resolution (test subjects are all seen in training)
# --------------------------------------------------------------------------- #
def match_subject(params, subject_content):
    """Free-form subject_content -> training subject_id, else None."""
    t = norm_text(subject_content)
    if not t:
        return None
    sid = params.get("subject_alias", {}).get(t)
    if sid is not None:
        return sid
    padded = " " + t + " "
    for disp_norm, s in params["_display_sorted"]:
        if len(disp_norm) >= 4 and (" " + disp_norm + " ") in padded:
            return s
    return None


def match_benchmark(params, benchmark):
    return params.get("benchmark_alias", {}).get(norm_bench(benchmark))


# --------------------------------------------------------------------------- #
# v1/v7 structured logit (kept for the v9 ensemble)
# --------------------------------------------------------------------------- #
def base_logit(params, inp):
    Lmu = params["logit_global"]
    sid = match_subject(params, inp.get("subject_content", ""))
    bkey = match_benchmark(params, inp.get("benchmark", ""))
    cond = norm_cond(inp.get("condition", ""))

    Ls = params["subject_logit"].get(sid, Lmu) if sid else Lmu
    Lb = params["benchmark_logit"].get(bkey, Lmu) if bkey else Lmu
    z = Ls + (Lb - Lmu)

    if bkey:
        Lbc = params["benchmark_cond_logit"].get(bkey + "||" + cond)
        if Lbc is not None:
            z += (Lbc - Lb)
    if sid and bkey:
        inter = params["subject_benchmark_inter"].get(sid + "||" + bkey)
        if inter is not None:
            z += inter
    return z


def base_prob(params, inp):
    return sigmoid(base_logit(params, inp))


# --------------------------------------------------------------------------- #
# v7 structured + item-easiness logit (for v9 ensemble)
# --------------------------------------------------------------------------- #
def v7_logit(params, inp):
    """Reimplementation of v7's base logit (without label calibration).

    Used by the v9 ensemble. The label-driven recalibration in v7's model.py
    stays at the ensemble level (applied after blending).
    """
    Lg = float(params["logit_global"])
    sid = match_subject(params, inp.get("subject_content", ""))
    bkey = match_benchmark(params, inp.get("benchmark", ""))
    cond = norm_cond(inp.get("condition", ""))

    SUBJ = params["subject_logit"]; BENCH = params["benchmark_logit"]
    BCOND = params.get("benchmark_cond_logit", {})
    SBINT = params.get("subject_benchmark_inter", {})
    BL = params.get("blend",
                    {"ws": 0.85, "wi": 0.5, "wb": 0.12, "wbc": 0.2, "wsb": 0.3})

    Ls = SUBJ.get(sid, Lg) if sid else Lg
    Lb = BENCH.get(bkey, Lg) if bkey else Lg
    ease = _v7_item_ease(params, inp.get("benchmark", ""),
                         inp.get("item_content", ""))
    z = (Lg + BL["ws"] * (Ls - Lg)
         + BL.get("wi", 0.5) * (ease - Lg)
         + BL.get("wb", 0.12) * (Lb - Lg))
    if bkey:
        lbc = BCOND.get(bkey + "||" + cond)
        if lbc is not None:
            z += BL.get("wbc", 0.2) * (lbc - Lb)
        if sid:
            sb = SBINT.get(sid + "||" + bkey)
            if sb is not None:
                z += BL.get("wsb", 0.3) * sb
    return z


def _v7_item_ease(params, benchmark, item):
    ie = params.get("item_ease")
    if not ie:
        return float(params["logit_global"])
    dim = int(ie["dim"]); IW = ie["w"]
    toks = _TOK.findall(norm_keep(item)[:4500])[:600]
    d = {}

    def add(name, v=1.0):
        idx = int.from_bytes(
            hashlib.blake2b(name.encode("utf-8", "ignore"),
                            digest_size=8).digest(), "little") % dim
        d[idx] = d.get(idx, 0.0) + v

    add("bias")
    add("benchmark=" + norm_keep(benchmark))
    add("benchmark_c=" + re.sub(r"[^a-z0-9]+", "", norm_keep(benchmark)))
    add("len=%d" % min(12, len(toks) // 40))
    for t in toks:
        add("tok=" + t)
    for a, b in zip(toks, toks[1:]):
        add("bi=%s_%s" % (a, b), 0.7)
    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return sum(IW[i] * (v / s) for i, v in d.items())


# --------------------------------------------------------------------------- #
# v8 MLP forward (pure-Python, optimized via column slices + list-comps)
# --------------------------------------------------------------------------- #
def _h_signed(feat, dim):
    raw = int.from_bytes(
        hashlib.blake2b(feat.encode("utf-8", "ignore"),
                        digest_size=8).digest(), "little")
    return raw % dim, 1.0 if (raw >> 33) & 1 else -1.0


def v8_feats(params, inp):
    """Build the same signed sparse feature dict that train_v8.py used.

    `subject_id` / `benchmark_id` resolved via the v1/v7 alias maps when the
    platform only supplies free-form `subject_content` / `benchmark` strings.
    """
    rt = params["_v8_runtime"]
    dim = rt["dim"]

    sid = inp.get("subject_id") or match_subject(params,
                                                  inp.get("subject_content", ""))
    bkey = inp.get("benchmark_id") or match_benchmark(params,
                                                       inp.get("benchmark", ""))
    benchmark = inp.get("benchmark", "")
    condition = inp.get("condition", "")
    subject_txt = inp.get("subject_content", "")
    item_txt = inp.get("item_content", "")

    d = {}

    def add(name, v=1.0):
        idx, sgn = _h_signed(name, dim)
        d[idx] = d.get(idx, 0.0) + sgn * v

    add("bias")
    bn = norm_text(benchmark)
    cn = norm_text(condition) or "none"
    add("benchmark=" + norm_keep(benchmark))
    add("benchmark_c=" + bn)
    add("cond=" + cn)
    add("bxc=" + bn + "_" + cn)
    if bkey:
        add("bench_id=" + bkey)

    subj_toks = _TOK.findall(norm_keep(subject_txt)[:rt["subj_chars"]])[:rt["subj_toks"]]
    for t in subj_toks:
        add("subj=" + t)
    for a, b in zip(subj_toks, subj_toks[1:]):
        add("sbi=" + a + "_" + b, 0.7)
    if sid:
        add("subj_id=" + sid)
        if bkey:
            add("sid_x_bid=" + sid + "_" + bkey, 0.8)

    item_toks = _TOK.findall(norm_keep(item_txt)[:rt["item_chars"]])[:rt["item_toks"]]
    add("len=%d" % min(12, len(item_toks) // 40))
    for t in item_toks:
        add("tok=" + t)
    for a, b in zip(item_toks, item_toks[1:]):
        add("bi=" + a + "_" + b, 0.7)

    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return {i: v / s for i, v in d.items()}


def v8_logit(params, inp):
    """Forward pass: h = ReLU(W1 x + b1); z = W2 . h + b2.

    Hot path optimizations:
      * W1 pre-sliced into DIM column tuples (one per hash idx)
      * inner accumulation done with list-comprehension + zip (CPython's
        fastest construct for element-wise float ops)
    """
    rt = params["_v8_runtime"]
    H = rt["h"]
    W1_cols = rt["W1_cols"]; b1 = rt["b1"]; W2 = rt["W2"]; b2 = rt["b2"]
    fd = v8_feats(params, inp)
    h = list(b1)
    for i, v in fd.items():
        col = W1_cols[i]
        h = [hj + v * cj for hj, cj in zip(h, col)]
    # ReLU + final linear
    z = b2
    for j in range(H):
        if h[j] > 0.0:
            z += W2[j] * h[j]
    return z


def v8_prob(params, inp):
    z = v8_logit(params, inp)
    return sigmoid(z)
