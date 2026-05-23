"""v13 acquisition_function: uncertainty sampling against v13's base prediction.

Returns -|p - 0.5| where p is the model's NO-LABEL prediction (so the
acquisition isn't contaminated by the label calibration we're trying to
inform). Pure stdlib.
"""

import featurelib as F
import model as M

PARAMS = F.load_params()


def acquisition_function(input):
    try:
        # Use the un-calibrated base prediction for acquisition.
        sid = F.match_subject(PARAMS, input.get("subject_content", ""))
        bid = F.match_benchmark(PARAMS, input.get("benchmark", ""))
        p = M._base_predict(sid, bid)
        s = -abs(p - 0.5)
        if s != s or s in (float("inf"), float("-inf")):
            return 0.0
        return float(s)
    except Exception:
        return 0.0
