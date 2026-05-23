"""v12 predict(): faithful port of austinqho/cs321m's per-(subject, benchmark)
shrinkage with per-benchmark prior.

Method (from github.com/austinqho/cs321m, ablations/per_subject_
benchmark_perbench_shrink/model.py):

    p = (k_sb + SHRINK_M * bench_rate[b]) / (n_sb + SHRINK_M)

    3-tier fallback:
        Tier 1: exact (subject, benchmark) cell
        Tier 2: per-subject totals shrunk toward bench_rate[b]
        Tier 3: bench_rate[b]  (or base_rate if benchmark unknown)

SHRINK_M = 20.0, the AQ default.

Differences from the upstream:
  - The upstream keyed pairs by raw (subject_content, benchmark) strings.
    The platform sends free-form strings, so we canonicalize via v7's
    subject_alias + longest-display-name-substring match and the
    benchmark_alias lookup. The shrinkage formula and fallback order
    are unchanged.
  - The `labeled` argument is accepted for API compatibility but
    ignored (AQ's predict does the same -- the label channel is not
    used). This isolates the structural-shrinkage claim from any
    calibration confounder.

Pure stdlib runtime (json, math, os, re).
"""

import math
from collections import defaultdict

import featurelib as F

P = F.load_params()
SHRINK_M = float(P.get("shrink_m", 20.0))
BASE_RATE = float(P.get("base_rate", 0.5))
BENCH_RATE = P.get("bench_rate", {})
PAIRS = P.get("pairs", {})
EPS = float(P.get("epsilon", 0.001))
SEP = "|||"
CLIP_LO = EPS
CLIP_HI = 1.0 - EPS

# Tier 2: per-subject totals derived once at module load (mirrors AQ).
_PER_SUBJECT = defaultdict(lambda: {"n": 0, "hits": 0})
for k, rec in PAIRS.items():
    sid = k.split(SEP, 1)[0]
    _PER_SUBJECT[sid]["n"] += rec["n"]
    _PER_SUBJECT[sid]["hits"] += rec["hits"]


def predict(input, labeled=None):
    """Return P(subject passes item).

    `labeled` is ignored (matches AQ upstream). To enable label-driven
    calibration, layer it externally (see v12-cal variants if added).
    """
    try:
        sid = F.match_subject(P, input.get("subject_content", ""))
        bid = F.match_benchmark(P, input.get("benchmark", ""))
        prior = BENCH_RATE.get(bid, BASE_RATE) if bid else BASE_RATE

        # Tier 1: exact (subject, benchmark) cell
        if sid is not None and bid is not None:
            rec = PAIRS.get(sid + SEP + bid)
            if rec is not None and rec["n"] > 0:
                p = ((rec["hits"] + SHRINK_M * prior)
                     / (rec["n"] + SHRINK_M))
                if not math.isfinite(p):
                    p = prior
                return float(min(CLIP_HI, max(CLIP_LO, p)))

        # Tier 2: per-subject totals shrunk toward bench_rate[b]
        if sid is not None:
            subj = _PER_SUBJECT.get(sid)
            if subj is not None and subj["n"] > 0:
                p = ((subj["hits"] + SHRINK_M * prior)
                     / (subj["n"] + SHRINK_M))
                if not math.isfinite(p):
                    p = prior
                return float(min(CLIP_HI, max(CLIP_LO, p)))

        # Tier 3: benchmark mean (or base rate if benchmark unknown)
        p = prior
        if not math.isfinite(p):
            p = BASE_RATE
        return float(min(CLIP_HI, max(CLIP_LO, p)))
    except Exception:
        return 0.5
