"""v9 predict(): logit-space ensemble of v7 (IRT family) and v8 (MLP).

    z = ALPHA * v7_logit + (1 - ALPHA) * v8_logit
    p = sigmoid(z), then mild shrink-to-0.5 + a small label-driven global
    shift on revealed labels.

ALPHA is read from baseline_params.json["v9_alpha"] so we can ship multiple
ensembles (a different ALPHA per zip) without recompiling code. Default 0.5.

v7 contributes structured per-subject ability, per-benchmark difficulty,
condition/interaction residuals, and the hashed-ngram item-easiness term.
v8 contributes the MLP signal over signed-hashed (subject+item+bench+cond+ids)
features. The reference's leaderboard win was an ensemble of these two
families; v9 implements the same in our own code.

Runtime is pure stdlib (hashlib/math/json/re/struct/base64): identical
sandbox profile to v1/v7 (which ran cleanly), unlike v2 (which hung).
"""

import math

import featurelib as F

P = F.load_params()
EPS = float(P.get("epsilon", 0.01))
ALPHA = float(P.get("v9_alpha", 0.5))
SHRINK_HALF = 0.04
SMOOTH = 0.20
CAL_MIN = 8
G_CAP = 0.6
G_N = 16.0
B_CAP = 0.4
B_N = 8.0

_ROUND = {}


def _base_logit(inp):
    return ALPHA * F.v7_logit(P, inp) + (1.0 - ALPHA) * F.v8_logit(P, inp)


def _calib(labeled):
    """Global + per-benchmark logit shift from revealed labels.

    Mirrors v7's structure but driven by the ensemble logit. Capped so that
    a thin/noisy revealed set can't move predictions far from the model.
    """
    k = id(labeled)
    if k in _ROUND:
        return _ROUND[k]
    res, byb = [], {}
    for ex in labeled:
        try:
            y = 1.0 if int(ex.get("label", 0)) == 1 else 0.0
        except (TypeError, ValueError):
            continue
        z = _base_logit(ex)
        p = F.sigmoid(z)
        tgt = (y + SMOOTH) / (1.0 + 2.0 * SMOOTH)
        p_c = min(0.995, max(0.005, p))
        r = math.log(tgt / (1.0 - tgt)) - math.log(p_c / (1.0 - p_c))
        res.append(r)
        byb.setdefault(F.norm_bench(ex.get("benchmark", "")), []).append(r)
    if len(res) < CAL_MIN:
        out = (0.0, {})
    else:
        m = sum(res) / len(res)
        g = max(-G_CAP, min(G_CAP, m * min(1.0, len(res) / G_N)))
        bs = {}
        for b, v in byb.items():
            if len(v) >= 2:
                lo = sum(v) / len(v)
                bs[b] = max(-B_CAP,
                            min(B_CAP, lo * min(1.0, len(v) / B_N)))
        out = (g, bs)
    _ROUND.clear(); _ROUND[k] = out
    return out


def predict(input, labeled=None):
    try:
        z = _base_logit(input)
        if labeled:
            g, bs = _calib(labeled)
            z += g + bs.get(F.norm_bench(input.get("benchmark", "")), 0.0)
        p = F.sigmoid(z)
        p = (1.0 - SHRINK_HALF) * p + SHRINK_HALF * 0.5
        if not math.isfinite(p):
            p = 0.5
        return float(min(1.0 - EPS, max(EPS, p)))
    except Exception:
        return 0.5
