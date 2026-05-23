"""Required Codabench entry point (v6): predict(input, labeled=None) -> float.

v6 = the AIMS "AI Measurement Science" textbook's prescribed pipeline for this
problem: a cold-start imputation model (the winning pure-stdlib hierarchical
empirical-Bayes Rasch, v1, real -0.67) PLUS the missing Prediction-Powered /
doubly-robust correction from the small revealed-label budget (textbook
ch. 7 PPI/DR + ch. 4 Fisher information + ch. 3 shrinkage).

  imputation:  z = v1.base_logit(input)                        (cold-start)
  correction:  z <- z + LAMBDA * delta_category                 (PPI / DR)

delta_category is a per-data-category log-odds offset estimated from the K
revealed labels of that category, with the three safeguards v4's raw offset
lacked (which is why v4 "added variance"):
  1. Fisher-information weighting: the one-step Newton offset
     sum(y - p) / sum(p*(1-p)) down-weights near-deterministic items.
  2. Empirical-Bayes partial pooling: each category offset is shrunk toward
     the globally-pooled offset by reliability r = n/(n+KAPPA); the global
     offset is itself shrunk toward 0.
  3. Power-tuning LAMBDA in [0,1]: LAMBDA=0 == exactly v1, so v6 cannot
     structurally regress below the -0.67 floor; LAMBDA is tuned
     conservatively on a shifted (leave-benchmarks-out) holdout.

Pure stdlib (no numpy/torch/network, no models.txt) — v1's runtime profile
that already ran cleanly on the platform.
"""

import math
import re

import featurelib as F

PARAMS = F.load_params()
_CAL = PARAMS.get("calib", {})
LAMBDA = float(_CAL.get("lambda", 0.0))      # 0 -> exactly v1 (safe floor)
KAPPA = float(_CAL.get("kappa", 12.0))       # per-category shrink to global
KAPPA_G = float(_CAL.get("kappa_g", 8.0))    # global shrink toward 0
CLIP = float(_CAL.get("clip", 1.25))         # cap |offset| (log-odds)
MC_FLOOR = float(_CAL.get("mc_floor", 0.0))
EPS = float(_CAL.get("eps", PARAMS.get("epsilon", 0.01)))
_MC_RE = re.compile(r"(?:^|\n)\s*[A-D][\)\.]\s|\boption\s+[A-D]\b", re.I)

_GKEY = "\x00g"
_CACHE = {}


def _sig(labeled):
    return (len(labeled), id(labeled),
            labeled[0].get("label") if labeled else None,
            labeled[-1].get("label") if labeled else None)


def _clip(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def _fit_offsets(labeled):
    """Per-category PPI/DR log-odds offsets: Fisher-weighted + EB-pooled."""
    by = {}
    g_num = g_den = 0.0
    for d in labeled:
        try:
            y = int(d["label"])
        except (KeyError, TypeError, ValueError):
            continue
        if y not in (0, 1):
            continue
        p = F.sigmoid(F.base_logit(PARAMS, d))
        w = p * (1.0 - p)                       # Fisher info at predicted point
        dom = F.input_domain(PARAMS, d) or _GKEY
        a = by.setdefault(dom, [0.0, 0.0, 0])
        a[0] += (y - p); a[1] += w; a[2] += 1
        g_num += (y - p); g_den += w
    n_g = sum(a[2] for a in by.values())
    d_g = g_num / (g_den + 1e-9)
    r_g = n_g / (n_g + KAPPA_G) if n_g else 0.0
    delta_g = r_g * _clip(d_g, -CLIP, CLIP)     # global, shrunk toward 0
    off = {_GKEY: delta_g}
    for dom, (num, den, n) in by.items():
        if dom == _GKEY:
            continue
        raw = _clip(num / (den + 1e-9), -CLIP, CLIP)
        r = n / (n + KAPPA)                     # partial pooling toward global
        off[dom] = delta_g + r * (raw - delta_g)
    return off


def predict(input, labeled=None):
    """Return P(subject passes item) as a native Python float in (0, 1)."""
    z = F.base_logit(PARAMS, input)

    if labeled and LAMBDA > 0.0:
        s = _sig(labeled)
        off = _CACHE.get(s)
        if off is None:
            off = _fit_offsets(labeled)
            _CACHE.clear()              # only this round's offsets are valid
            _CACHE[s] = off
        dom = F.input_domain(PARAMS, input) or _GKEY
        z += LAMBDA * off.get(dom, off.get(_GKEY, 0.0))

    p = F.sigmoid(z)
    if MC_FLOOR > 0.0 and _MC_RE.search(str(input.get("item_content", "") or "")):
        p = MC_FLOOR + (1.0 - MC_FLOOR) * p
    if not math.isfinite(p):
        p = 0.5
    return float(F.clamp(p, EPS, 1.0 - EPS))
