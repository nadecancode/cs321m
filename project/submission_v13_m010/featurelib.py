"""Shared utilities for v13 (per-(subject, benchmark) shrinkage with
additive-logit Tier 2 fallback + label-channel calibration).

Pure stdlib (json, math, os, re). No numpy / network / torch.
"""

import json
import math
import os
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_CACHE = {}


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


def norm_text(s):
    return "" if s is None else _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_bench(s):
    return norm_text(s)


def norm_cond(s):
    t = norm_text(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def load_params(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "baseline_params.json")
    if path in _CACHE:
        return _CACHE[path]
    with open(path, "r", encoding="utf-8") as fh:
        params = json.load(fh)
    params["_display_sorted"] = sorted(
        params.get("subject_display", {}).items(),
        key=lambda kv: len(kv[0]), reverse=True,
    )
    _CACHE[path] = params
    return params


def match_subject(params, subject_content):
    t = norm_text(subject_content)
    if not t:
        return None
    sid = params.get("subject_alias", {}).get(t)
    if sid is not None:
        return sid
    padded = " " + t + " "
    for disp_norm, s in params.get("_display_sorted", []):
        if len(disp_norm) >= 4 and (" " + disp_norm + " ") in padded:
            return s
    return None


def match_benchmark(params, benchmark):
    return params.get("benchmark_alias", {}).get(norm_bench(benchmark))
