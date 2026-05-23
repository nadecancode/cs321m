"""Shared, dependency-free feature logic for the Predictive AI Evaluation
Challenge baseline.

This module is intentionally pure-stdlib (no numpy / torch / network) so it runs
unchanged inside the network-isolated submission sandbox. Both ``model.py`` and
``labeling.py`` import from here, and all three ship together in the ZIP.

Model (Rasch-style additive logit, PGE "Stage 1" + simple maps):

    logit(p) = L_subject
             + (L_benchmark        - L_global)        # benchmark difficulty
             + (L_benchmark,cond   - L_benchmark)     # condition offset
             + (L_subject,benchmark - L_subject - L_benchmark + L_global)

Every term is an empirical-Bayes shrunken logit estimated offline from the
public ``measurement-db`` responses. Unknown keys back off to their parent:
a cold-start / brand-new benchmark contributes a 0 offset, so the prediction
gracefully degrades to the subject's overall ability prior (which the spec
itself calls "already a reasonable baseline" because every test subject is
seen in training).
"""

import json
import math
import os
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_CACHE = {}


# --------------------------------------------------------------------------- #
# numeric helpers
# --------------------------------------------------------------------------- #
def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def sigmoid(z):
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def logit(p):
    p = clamp(p, 1e-6, 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


# --------------------------------------------------------------------------- #
# text normalization
# --------------------------------------------------------------------------- #
def norm_text(s):
    if s is None:
        return ""
    return _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_cond(s):
    t = norm_text(s)
    if t in ("", "none", "null", "nan", "na"):
        return "none"
    return t


def norm_bench(s):
    return norm_text(s)


# --------------------------------------------------------------------------- #
# param loading
# --------------------------------------------------------------------------- #
def load_params(path=None):
    """Load (and memoize) the baked baseline parameter table."""
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             "baseline_params.json")
    if path in _CACHE:
        return _CACHE[path]
    with open(path, "r", encoding="utf-8") as fh:
        params = json.load(fh)
    # Pre-sort subject display names longest-first for greedy substring match.
    params["_display_sorted"] = sorted(
        params.get("subject_display", {}).items(),
        key=lambda kv: len(kv[0]),
        reverse=True,
    )
    _CACHE[path] = params
    return params


# --------------------------------------------------------------------------- #
# subject / benchmark resolution (test subjects are all seen in training)
# --------------------------------------------------------------------------- #
def match_subject(params, subject_content):
    """Map a free-form subject description to a training subject_id.

    Strategy (most → least precise): exact alias, then longest known
    display-name as a substring. Returns None when nothing matches, in which
    case the caller backs off to the global ability prior.
    """
    t = norm_text(subject_content)
    if not t:
        return None
    sid = params.get("subject_alias", {}).get(t)
    if sid is not None:
        return sid
    padded = " " + t + " "
    for disp_norm, s in params["_display_sorted"]:
        if len(disp_norm) >= 4 and (" " + disp_norm + " ") in padded:
            return s
    return None


def match_benchmark(params, benchmark):
    return params.get("benchmark_alias", {}).get(norm_bench(benchmark))


def input_domain(params, inp):
    """Data-category (domain) of an input, or None if benchmark unknown."""
    bkey = match_benchmark(params, inp.get("benchmark", ""))
    return params.get("benchmark_domain", {}).get(bkey) if bkey else None


# --------------------------------------------------------------------------- #
# core prediction
# --------------------------------------------------------------------------- #
def base_logit(params, inp):
    """Additive-logit score for one (subject, item, benchmark, condition)."""
    Lmu = params["logit_global"]
    sid = match_subject(params, inp.get("subject_content", ""))
    bkey = match_benchmark(params, inp.get("benchmark", ""))
    cond = norm_cond(inp.get("condition", ""))

    Ls = params["subject_logit"].get(sid, Lmu) if sid else Lmu
    Lb = params["benchmark_logit"].get(bkey, Lmu) if bkey else Lmu

    z = Ls + (Lb - Lmu)

    if bkey:
        Lbc = params["benchmark_cond_logit"].get(bkey + "||" + cond)
        if Lbc is not None:
            z += (Lbc - Lb)

    if sid and bkey:
        inter = params["subject_benchmark_inter"].get(sid + "||" + bkey)
        if inter is not None:
            z += inter

    # v4 additions: domain main + subject x domain (multidimensional ability,
    # matches the metric's data-category stratification) + subject x condition.
    # All are heavily-shrunk residuals -> ~0 without support, so v4 degrades
    # exactly to v1 and cannot meaningfully regress.
    dom = params.get("benchmark_domain", {}).get(bkey) if bkey else None
    if dom is not None:
        Ld = params.get("domain_logit", {}).get(dom)
        if Ld is not None:
            z += (Ld - Lmu)
        if sid:
            sd = params.get("subject_domain_inter", {}).get(sid + "||" + dom)
            if sd is not None:
                z += sd
    if sid:
        sc = params.get("subject_cond_inter", {}).get(sid + "||" + cond)
        if sc is not None:
            z += sc

    return z


def base_prob(params, inp):
    return sigmoid(base_logit(params, inp))
