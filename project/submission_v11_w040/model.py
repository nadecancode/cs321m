"""v11: v7 + subject x condition interaction.

z = Lg
    + ws  * (Lsubj           - Lg)
    + wi  * (item_ease       - Lg)
    + wb  * (Lbench          - Lg)
    + wbc * (Lbench,cond     - Lbench)
    + wsb *  subj_bench_interaction
    + wsc * (Lsubj,cond      - Lsubj)        # NEW in v11

The new term captures how a given subject benefits (or suffers) from a
given test condition, relative to that subject's overall ability. Strong
shrinkage in training (K_SUBJ_COND=10) toward L_subject means cold cells
contribute ~0 effect -- v11 reduces to v7 in those cases.

Setting WSC=0 reproduces v7 exactly (verified offline). All other
calibration constants are v7's verbatim; the only diff is the wsc term.
"""

import hashlib
import math
import re

import featurelib as F

P = F.load_params()
Lg = float(P["logit_global"])
SUBJ = P["subject_logit"]
BENCH = P["benchmark_logit"]
BCOND = P.get("benchmark_cond_logit", {})
SBINT = P.get("subject_benchmark_inter", {})
SCOND = P.get("subject_cond_logit", {})          # NEW
IE = P.get("item_ease", {"dim": 1, "w": [0.0]})
IDIM = int(IE["dim"])
IW = IE["w"]
BL = P.get("blend", {"ws": 0.85, "wi": 0.5, "wb": 0.12,
                     "wbc": 0.2, "wsb": 0.3, "wsc": 0.2})
C = P.get("calib", {"eps": 0.02, "shrink_half": 0.05, "smooth": 0.22,
                    "g_cap": 0.8, "g_n": 16.0, "b_cap": 0.5, "b_n": 8.0})
EPS = float(C["eps"])
WSC = float(BL.get("wsc", 0.20))
_TOK = re.compile(r"[a-z0-9][a-z0-9_+./-]*")
_ROUND = {}


def _nrm(s):
    return " ".join(str(s or "").lower().split())


def _ih(feat):
    return int.from_bytes(
        hashlib.blake2b(feat.encode("utf-8", "ignore"),
                        digest_size=8).digest(), "little") % IDIM


def _ease(benchmark, item):
    toks = _TOK.findall(_nrm(item)[:4500])[:600]
    d = {}

    def add(name, v=1.0):
        i = _ih(name)
        d[i] = d.get(i, 0.0) + v

    add("bias")
    add("benchmark=" + _nrm(benchmark))
    add("benchmark_c=" + re.sub(r"[^a-z0-9]+", "", _nrm(benchmark)))
    add("len=%d" % min(12, len(toks) // 40))
    for t in toks:
        add("tok=" + t)
    for a, b in zip(toks, toks[1:]):
        add("bi=%s_%s" % (a, b), 0.7)
    s = math.sqrt(sum(v * v for v in d.values())) or 1.0
    return sum(IW[i] * (v / s) for i, v in d.items())


def _base_logit(inp):
    sid = F.match_subject(P, inp.get("subject_content", ""))
    bkey = F.match_benchmark(P, inp.get("benchmark", ""))
    cond = F.norm_cond(inp.get("condition", ""))
    Ls = SUBJ.get(sid, Lg) if sid else Lg
    Lb = BENCH.get(bkey, Lg) if bkey else Lg
    ease = _ease(inp.get("benchmark", ""), inp.get("item_content", ""))
    z = (Lg + BL["ws"] * (Ls - Lg) + BL["wi"] * (ease - Lg)
         + BL["wb"] * (Lb - Lg))
    if bkey:
        lbc = BCOND.get(bkey + "||" + cond)
        if lbc is not None:
            z += BL.get("wbc", 0.2) * (lbc - Lb)
        if sid:
            sb = SBINT.get(sid + "||" + bkey)
            if sb is not None:
                z += BL.get("wsb", 0.3) * sb
    # NEW v11 term: per-subject condition residual
    if sid and WSC != 0.0:
        lsc = SCOND.get(sid + "||" + cond)
        if lsc is not None:
            z += WSC * (lsc - Ls)
    return z


def _calib(labeled):
    k = id(labeled)
    if k in _ROUND:
        return _ROUND[k]
    sm = C["smooth"]
    res, byb = [], {}
    for ex in labeled:
        try:
            y = 1.0 if int(ex.get("label", 0)) == 1 else 0.0
        except (TypeError, ValueError):
            continue
        p = F.sigmoid(_base_logit(ex))
        tgt = (y + sm) / (1.0 + 2.0 * sm)
        r = math.log(tgt / (1.0 - tgt)) - math.log(
            min(.995, max(.005, p)) / (1.0 - min(.995, max(.005, p))))
        res.append(r)
        byb.setdefault(F.norm_bench(ex.get("benchmark", "")), []).append(r)
    if not res:
        out = (0.0, {})
    else:
        m = sum(res) / len(res)
        g = max(-C["g_cap"], min(C["g_cap"], m * min(1.0, len(res) / C["g_n"])))
        bs = {}
        for b, v in byb.items():
            if len(v) >= 2:
                lo = sum(v) / len(v)
                bs[b] = max(-C["b_cap"], min(C["b_cap"],
                            lo * min(1.0, len(v) / C["b_n"])))
        out = (g, bs)
    _ROUND.clear()
    _ROUND[k] = out
    return out


def predict(input, labeled=None):
    try:
        z = _base_logit(input)
        if labeled:
            g, bs = _calib(labeled)
            z += g + bs.get(F.norm_bench(input.get("benchmark", "")), 0.0)
        p = F.sigmoid(z)
        p = (1.0 - C["shrink_half"]) * p + C["shrink_half"] * 0.5
        if not math.isfinite(p):
            p = 0.5
        return float(min(1.0 - EPS, max(EPS, p)))
    except Exception:
        return 0.5
