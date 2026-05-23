"""Optional Codabench entry point (v3): acquisition_function(input) -> float.

Fisher information at the predicted ability (organizers' default
MaxInfoStrategy): 2PL  I(theta) = a^2 * P * (1 - P).  Pure numpy/stdlib,
finite float always; on any failure returns 0.0 so the platform's uniform
random-label fallback applies and predict() still runs.
"""

import math

try:
    import featurelib_v3 as FL
    import model as M
    _OK = M._OK
except Exception:
    _OK = False


def acquisition_function(input):
    if not _OK:
        return 0.0
    try:
        theta, b, a, c, z, dom = FL.terms(M.ART, input)
        p = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, z))))
        info = (a * a) * p * (1.0 - p)
        if info != info or info in (float("inf"), float("-inf")):
            return 0.0
        return float(info)
    except Exception:
        return 0.0
