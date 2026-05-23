"""Optional Codabench entry point (v2): acquisition_function(input) -> float.

Fisher information at the predicted ability — the organizers' own default
(`torch_measure.cat.MaxInfoStrategy` / `fisher_information`):

    2PL:  I(theta) = a^2 * P * (1 - P),   P = sigmoid(a*(theta - b))

Labeling the most-informative items most tightens the local logistic fit,
giving the per-domain calibration in model.py the best anchors.

Defensive by design: returns a finite native float always; on any failure it
returns 0.0 for every candidate, so the platform's documented fallback
(uniform-random label selection) kicks in and predict() still runs.
"""

import math

try:
    import featurelib_v2 as FL
    import model as M
    _OK = M._OK
except Exception:
    _OK = False


def acquisition_function(input):
    """Higher = more desirable to reveal this label."""
    if not _OK:
        return 0.0
    try:
        st = M._encoder()
        if st is None:
            return 0.0
        theta, b, a, c, z, dom = FL.terms(M.ART, st, input)
        zc = max(-60.0, min(60.0, z))
        p = 1.0 / (1.0 + math.exp(-zc))
        info = (a * a) * p * (1.0 - p)
        if info != info or info in (float("inf"), float("-inf")):
            return 0.0
        return float(info)
    except Exception:
        return 0.0
