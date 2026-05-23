"""v8 predict(): pure MLP on signed-hashed features.

z = MLP(feats(subject + item + benchmark + condition + ids))
p = sigmoid(z)

Trained offline by `train_v8.py` on raw responses with reservoir-sampled
balanced mix per benchmark. The forward pass runs in pure Python from
base64-packed float32 weights (no numpy, no network) -- the same runtime
profile that ran cleanly for v1/v7.

A conservative shrink-to-0.5 + log-loss clip is applied after the
sigmoid. Adaptive-label calibration is intentionally minimal in v8 standalone
(the structured v9 ensemble carries the label channel through v7's terms).
"""

import math

import featurelib as F

P = F.load_params()
EPS = float(P.get("epsilon", 0.01))
SHRINK_HALF = 0.05      # mild pull toward 0.5 to bound BCE loss
SMOOTH = 0.18           # smoothed-target for the global label-shift fallback
CAL_MIN = 8
G_CAP = 0.6
G_N = 16.0

_ROUND = {}


def _calib(labeled):
    """Tiny global-shift calibration on the revealed labels.

    Smoothed-target residual, count-weighted, capped. Cheaper than the
    per-benchmark version inside v7 because v8 already memorizes
    per-benchmark / per-subject signal in its weights; the residual here is
    primarily a global mean-shift safety net.
    """
    k = id(labeled)
    if k in _ROUND:
        return _ROUND[k]
    res = []
    for ex in labeled:
        try:
            y = 1.0 if int(ex.get("label", 0)) == 1 else 0.0
        except (TypeError, ValueError):
            continue
        z = F.v8_logit(P, ex)
        p = F.sigmoid(z)
        tgt = (y + SMOOTH) / (1.0 + 2.0 * SMOOTH)
        p_c = min(0.995, max(0.005, p))
        res.append(math.log(tgt / (1.0 - tgt))
                   - math.log(p_c / (1.0 - p_c)))
    if len(res) < CAL_MIN:
        out = 0.0
    else:
        m = sum(res) / len(res)
        out = max(-G_CAP, min(G_CAP, m * min(1.0, len(res) / G_N)))
    _ROUND.clear(); _ROUND[k] = out
    return out


def predict(input, labeled=None):
    try:
        z = F.v8_logit(P, input)
        if labeled:
            z += _calib(labeled)
        p = F.sigmoid(z)
        p = (1.0 - SHRINK_HALF) * p + SHRINK_HALF * 0.5
        if not math.isfinite(p):
            p = 0.5
        return float(min(1.0 - EPS, max(EPS, p)))
    except Exception:
        return 0.5
