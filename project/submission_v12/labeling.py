"""v12 acquisition_function: uncertainty sampling against v12's prediction.

Pure stdlib. AQ's upstream does not provide a labeling.py; we add this
one because the eval protocol calls it (defaults to random if missing,
which is information-equivalent but noisier). Returning -|p - 0.5|
gives the platform a deterministic, non-NaN signal proportional to
uncertainty.
"""

import model
import featurelib as F

PARAMS = F.load_params()


def acquisition_function(input):
    try:
        p = float(model.predict(input))
        s = -abs(p - 0.5)
        if s != s or s in (float("inf"), float("-inf")):
            return 0.0
        return float(s)
    except Exception:
        return 0.0
