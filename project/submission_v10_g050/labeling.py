"""v10 acquisition_function: uncertainty sampling on the additive-blend logit."""

import featurelib as F

P = F.load_params()
GAMMA = float(P.get("v10_gamma", 0.2))


def acquisition_function(input):
    try:
        z = F.v7_logit(P, input)
        if GAMMA != 0.0:
            z += GAMMA * F.v8_logit(P, input)
        p = F.sigmoid(z)
        s = -abs(p - 0.5)
        if s != s or s in (float("inf"), float("-inf")):
            return 0.0
        return float(s)
    except Exception:
        return 0.0
