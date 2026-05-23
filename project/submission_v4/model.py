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

import featurelib as F

# Loaded once when the platform imports this module.
PARAMS = F.load_params()
EPS = PARAMS.get("epsilon", 0.01)          # log-loss safety clip
CAL_MIN = 6                                 # min revealed labels to calibrate
CAL_LAMBDA = 25.0                           # ridge anchoring Platt to identity
CAL_NEWTON_STEPS = 25
DOM_MIN = 4                                 # min same-domain labels for offset
DOM_KAPPA = 10.0                            # shrink per-domain offset toward 0
DOM_CLIP = 1.0

_CAL_CACHE = {}
_DOM_CACHE = {}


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


def _fit_domain_offsets(labeled, a, b):
    """Shrunk per-data-category logit offset from the revealed labels.

    The metric is stratified by data category and the platform reveals K
    labels per category, so a per-domain offset learned from those REAL
    test-time labels directly targets the scored metric and adapts to the
    true distribution (unlike any offline-tuned constant). Heavily shrunk
    toward 0 so a thin/biased label set barely moves it.
    """
    by = {}
    for d in labeled:
        try:
            y = int(d["label"])
        except (KeyError, TypeError, ValueError):
            continue
        if y not in (0, 1):
            continue
        dom = F.input_domain(PARAMS, d)
        if dom is None:
            continue
        by.setdefault(dom, []).append((a * F.base_logit(PARAMS, d) + b, y))
    off = {}
    for dom, rows in by.items():
        n = len(rows)
        if n < DOM_MIN:
            continue
        ybar = min(max(sum(r[1] for r in rows) / n, 0.02), 0.98)
        pbar = min(max(sum(F.sigmoid(r[0]) for r in rows) / n, 0.02), 0.98)
        raw = math.log(ybar / (1 - ybar)) - math.log(pbar / (1 - pbar))
        off[dom] = F.clamp(n / (n + DOM_KAPPA) * raw, -DOM_CLIP, DOM_CLIP)
    return off


def predict(input, labeled=None):
    """Return P(subject passes item) as a native Python float in (0, 1)."""
    z = F.base_logit(PARAMS, input)

    if labeled:
        sig = _labeled_signature(labeled)
        cal = _CAL_CACHE.get(sig)
        if cal is None:
            cal = _fit_calibration(labeled)
            dof = _fit_domain_offsets(labeled, cal[0], cal[1])
            _CAL_CACHE.clear()          # only the current round's cal is useful
            _DOM_CACHE.clear()
            _CAL_CACHE[sig] = cal
            _DOM_CACHE[sig] = dof
        a, b = cal
        z = a * z + b
        dom = F.input_domain(PARAMS, input)
        if dom is not None:
            z += _DOM_CACHE[sig].get(dom, 0.0)

    p = F.sigmoid(z)
    if not math.isfinite(p):
        p = 0.5
    return float(F.clamp(p, EPS, 1.0 - EPS))
