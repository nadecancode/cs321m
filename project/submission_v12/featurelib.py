"""Minimal shared utilities for v12.

v12 is a faithful port of austinqho/cs321m's per-(subject, benchmark)
shrinkage method. The platform sends `subject_content` and `benchmark`
as free-form strings -- this module canonicalizes them into the
training-time subject_id / benchmark_id so the pair-lookup hits.

Pure stdlib (json, math, os, re). No numpy, no network, no torch.
"""

import json
import math
import os
import re

_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_CACHE = {}


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def norm_text(s):
    return "" if s is None else _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_bench(s):
    return norm_text(s)


def load_params(path=None):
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


def match_subject(params, subject_content):
    """Free-form subject_content -> training subject_id, else None.

    Same heuristic as v1/v7: exact alias lookup, then longest known
    display-name as a substring.
    """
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
