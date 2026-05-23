"""Required Codabench entry point: predict(input, labeled=None) -> float.

Baseline = Rasch-style additive-logit (see featurelib.py) + optional
per-benchmark calibration from the adaptive-labeling channel.

Design constraints honored:
  * Pure stdlib: no torch / numpy / sentence-transformers, no network. Runs in
    the network-isolated sandbox with an empty requirements.txt.
  * Params loaded once at module scope (cheap JSON), reused across all
    predict() calls in a round.
  * `labeled` is the same list on every call within a round, so the calibration
    offsets are computed once and cached, keyed by the labeled-set signature.
"""

import math
import re

import featurelib as F

# Loaded once when the platform imports this module.
PARAMS = F.load_params()
# Calibration for the OOD over-confidence gap (offline ~-0.52 -> real -0.67):
# a global logit temperature shrinks too-extreme probabilities on the harder
# real distribution; a guessing floor bounds log-loss on multiple-choice
# items. Chosen on a proxy anchored to the real v1 score (calibrate_v5.py).
_CAL = PARAMS.get("calib", {})
TEMP = float(_CAL.get("T", 1.0))           # >1 = less confident
MC_FLOOR = float(_CAL.get("mc_floor", 0.0))
EPS = float(_CAL.get("eps", PARAMS.get("epsilon", 0.01)))
_MC_RE = re.compile(r"(?:^|\n)\s*[A-D][\)\.]\s|\boption\s+[A-D]\b", re.I)
CAL_MIN = 6                                 # min revealed labels to calibrate
CAL_LAMBDA = 25.0                           # ridge anchoring Platt to identity
CAL_NEWTON_STEPS = 25

_CAL_CACHE = {}


def _labeled_signature(labeled):
    return (len(labeled),
            id(labeled),
            labeled[0].get("label") if labeled else None,
            labeled[-1].get("label") if labeled else None)


def _fit_calibration(labeled):
    """Ridge-regularized global Platt scaling: p = sigmoid(a*z + b).

    `z` is the base additive logit. We fit (a, b) by L2-penalized Newton's
    method anchored at the identity transform (a=1, b=0), so a thin or noisy
    revealed set barely moves the calibrator while a large, informative one
    can correct genuine miscalibration / distribution shift. Modeling the
    *relationship* (rather than a marginal pass-rate offset) is what makes
    this robust to the uncertainty-biased sampling in labeling.py — exactly
    the one-parameter-style Platt calibration the handbook recommends.

    A global monotone transform leaves overall ranking (AUC) unchanged and
    only re-scales calibration, so the scored configuration cannot regress
    far below the no-label baseline.
    """
    zs, ys = [], []
    for d in labeled:
        try:
            y = int(d["label"])
        except (KeyError, TypeError, ValueError):
            continue
        if y not in (0, 1):
            continue
        zs.append(F.base_logit(PARAMS, d))
        ys.append(y)
    if len(ys) < CAL_MIN:
        return (1.0, 0.0)

    a, b = 1.0, 0.0
    lam = CAL_LAMBDA
    for _ in range(CAL_NEWTON_STEPS):
        ga = lam * (a - 1.0)
        gb = lam * b
        haa = lam + 1e-9
        hbb = lam + 1e-9
        hab = 0.0
        for z, y in zip(zs, ys):
            p = F.sigmoid(a * z + b)
            w = p * (1.0 - p)
            r = p - y
            ga += r * z
            gb += r
            haa += w * z * z
            hbb += w
            hab += w * z
        det = haa * hbb - hab * hab
        if abs(det) < 1e-12:
            break
        da = (hbb * ga - hab * gb) / det
        db = (haa * gb - hab * ga) / det
        a -= da
        b -= db
        if abs(da) + abs(db) < 1e-7:
            break
    if not (math.isfinite(a) and math.isfinite(b)):
        return (1.0, 0.0)
    return (a, b)


def predict(input, labeled=None):
    """Return P(subject passes item) as a native Python float in (0, 1)."""
    z = F.base_logit(PARAMS, input)

    if labeled:
        sig = _labeled_signature(labeled)
        cal = _CAL_CACHE.get(sig)
        if cal is None:
            cal = _fit_calibration(labeled)
            _CAL_CACHE.clear()          # only the current round's cal is useful
            _CAL_CACHE[sig] = cal
        a, b = cal
        z = a * z + b

    # OOD over-confidence fix: global logit temperature (monotone -> cannot
    # change ranking/AUC, only de-sharpens probabilities for the harder real
    # distribution), then a guessing floor on detected multiple-choice items.
    z = z / TEMP
    p = F.sigmoid(z)
    if MC_FLOOR > 0.0 and _MC_RE.search(str(input.get("item_content", "") or "")):
        p = MC_FLOOR + (1.0 - MC_FLOOR) * p
    if not math.isfinite(p):
        p = 0.5
    return float(F.clamp(p, EPS, 1.0 - EPS))
