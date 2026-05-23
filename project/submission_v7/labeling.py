"""Optional Codabench entry point: acquisition_function(input) -> float.

Uncertainty sampling. The platform calls this once per candidate, reveals the
top-K per data category, and feeds those labels to predict(). Labeling the
items the base model is least sure about (predicted prob nearest 0.5) yields
the most informative anchors for the per-benchmark calibration in model.py.

Properties required by the spec, all satisfied here:
  * pure function of the single input (no cross-candidate state needed), so it
    is robust to the once-per-candidate calling convention;
  * always returns a finite, non-NaN native float (never triggers the
    random-selection fallback);
  * pure stdlib, loaded once at module scope.
"""

import featurelib as F

PARAMS = F.load_params()


def acquisition_function(input):
    """Higher = more desirable to label. Peaks at predicted prob == 0.5."""
    p = F.base_prob(PARAMS, input)
    score = -abs(p - 0.5)            # in [-0.5, 0.0]; uncertain items score high
    if score != score or score in (float("inf"), float("-inf")):
        return 0.0
    return float(score)
