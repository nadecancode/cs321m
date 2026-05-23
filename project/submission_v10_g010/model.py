"""v10 predict(): additive-residual blend.

    z = v7_logit + GAMMA * v8_logit
    p = sigmoid(z), then v7's exact shrink + label-driven calibration.

Why this differs from v9:

    v9 was a convex blend `z = alpha*v7 + (1-alpha)*v8` and the real leaderboard
    showed a non-monotonic shape -- alpha=0.7 (most v7) scored WORSE than
    alpha=0.5 / 0.3.  That is the signature of convex blending shrinking v7's
    well-calibrated logits toward zero.  Real scores:

        v9 a=0.3  =  -0.64     v9 a=0.5  =  -0.64     v9 a=0.7  =  -0.71
        v7 alone  =  -0.61     v8 alone  =  -0.77

v10 leaves v7's logit at full magnitude and adds v8 as a small residual.
GAMMA=0 must recover v7 EXACTLY (the safety floor); GAMMA>0 layers v8's
content signal on top.  All calibration constants are v7's verbatim so the
identity holds.

GAMMA is read from baseline_params.json["v10_gamma"], so each blend in the
grid is a config-only diff with no code change.
"""

import math

import featurelib as F

P = F.load_params()
EPS = float(P.get("epsilon", 0.01))
GAMMA = float(P.get("v10_gamma", 0.2))

# v7's calibration constants -- copied verbatim so GAMMA=0 reproduces v7.
SHRINK_HALF = 0.05
SMOOTH = 0.22
G_CAP = 0.8
G_N = 16.0
B_CAP = 0.5
B_N = 8.0
CAL_MIN = 2

_ROUND = {}


def _base_logit(inp):
    z = F.v7_logit(P, inp)
    if GAMMA != 0.0:
        z += GAMMA * F.v8_logit(P, inp)
    return z


def _calib(labeled):
    """Smoothed-target global + per-benchmark logit shift on revealed labels.

    Mirrors v7/v9; capped and count-weighted so a thin set can't move the
    model far. Cache keyed on `id(labeled)` -- the platform passes the same
    list on every call in a round.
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
