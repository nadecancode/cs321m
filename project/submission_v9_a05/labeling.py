"""v9 acquisition_function: uncertainty sampling on the ensemble probability."""

import math

import featurelib as F

P = F.load_params()
ALPHA = float(P.get("v9_alpha", 0.5))


def acquisition_function(input):
    try:
        z = ALPHA * F.v7_logit(P, input) + (1.0 - ALPHA) * F.v8_logit(P, input)
        p = F.sigmoid(z)
        s = -abs(p - 0.5)
        if s != s or s in (float("inf"), float("-inf")):
            return 0.0
        return float(s)
    except Exception:
        return 0.0
