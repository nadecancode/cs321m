"""v8 acquisition_function: uncertainty sampling under the v8 MLP.

Properties (per spec): finite native float, pure function of one input,
pure stdlib, loaded once at module scope.
"""

import featurelib as F

P = F.load_params()


def acquisition_function(input):
    try:
        p = F.v8_prob(P, input)
        s = -abs(p - 0.5)              # in [-0.5, 0.0]; uncertain items high
        if s != s or s in (float("inf"), float("-inf")):
            return 0.0
        return float(s)
    except Exception:
        return 0.0
