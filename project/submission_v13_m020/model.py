"""v13 predict(): v12 (AQ method) with three layered improvements.

Base prediction (3-tier as in v12):

    Tier 1: p = (k_sb + SHRINK_M * bench_rate[b]) / (n_sb + SHRINK_M)
    Tier 2: NEW additive-logit Rasch-style fallback
              p = sigmoid(logit(subj_rate_shrunk)
                          + logit(bench_rate[b]) - logit(base_rate))
            where subj_rate_shrunk pulls toward base_rate with same SHRINK_M.
    Tier 3: bench_rate[b]   (or base_rate if benchmark unknown)

Tier 2 was v12's biggest weakness: for known subjects with large data,
v12's `(subj_hits + SHRINK_M * prior) / (subj_n + SHRINK_M)` collapses to
the subject's overall mean -- ignoring benchmark difficulty. The
additive-logit fix above keeps benchmark awareness in the fallback path.

Layered on top: a v7-style smoothed-target label calibration. Revealed
labels (K=5 per category) drive a global + per-benchmark logit shift,
count-weighted and capped so a thin/noisy revealed set can't move the
model far. Same structure that has been consistently helpful for the
EB-Rasch family across versions.

SHRINK_M is read from baseline_params.json["shrink_m"] so a grid over
{10, 20, 50, ...} requires no code change.

Pure stdlib (math, collections, re).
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

# v7-style label calibration constants.
SMOOTH = 0.20
G_CAP = 0.5
G_N = 16.0
B_CAP = 0.4
B_N = 8.0

# Tier 2: per-subject totals derived once at module load.
_PER_SUBJECT = defaultdict(lambda: {"n": 0, "hits": 0})
for k, rec in PAIRS.items():
    sid = k.split(SEP, 1)[0]
    _PER_SUBJECT[sid]["n"] += rec["n"]
    _PER_SUBJECT[sid]["hits"] += rec["hits"]

# Pre-computed logit of base rate; used in Tier 2 shift.
_L_BASE = F.logit(max(EPS, min(1.0 - EPS, BASE_RATE)))
_ROUND = {}        # cache per-round calibration


def _base_predict(sid, bid):
    """Tier-based base prediction WITHOUT label calibration.

    Returned probability in (0, 1) -- still clipped externally before
    log-loss but kept un-shrunk here so the label channel sees the model's
    actual prediction.
    """
    prior = BENCH_RATE.get(bid, BASE_RATE) if bid else BASE_RATE
    # Tier 1: exact pair shrunk toward bench rate
    if sid is not None and bid is not None:
        rec = PAIRS.get(sid + SEP + bid)
        if rec is not None and rec["n"] > 0:
            p = (rec["hits"] + SHRINK_M * prior) / (rec["n"] + SHRINK_M)
            if math.isfinite(p):
                return min(CLIP_HI, max(CLIP_LO, p))
    # Tier 2 (NEW): additive-logit Rasch fallback
    if sid is not None:
        subj = _PER_SUBJECT.get(sid)
        if subj is not None and subj["n"] > 0:
            subj_rate = ((subj["hits"] + SHRINK_M * BASE_RATE)
                         / (subj["n"] + SHRINK_M))
            subj_rate = min(1.0 - EPS, max(EPS, subj_rate))
            if bid is not None:
                bench_rate = min(1.0 - EPS, max(EPS, prior))
                z = F.logit(subj_rate) + F.logit(bench_rate) - _L_BASE
                p = F.sigmoid(z)
            else:
                p = subj_rate
            if math.isfinite(p):
                return min(CLIP_HI, max(CLIP_LO, p))
    # Tier 3: benchmark mean / global base
    p = prior
    if not math.isfinite(p):
        p = BASE_RATE
    return min(CLIP_HI, max(CLIP_LO, p))


def _calib(labeled):
    """v7-style smoothed-target global + per-benchmark logit shift.

    Cached per round on id(labeled). Capped + count-weighted so thin or
    noisy revealed sets can't move the model far.
    """
    k = id(labeled)
    if k in _ROUND:
        return _ROUND[k]
    res, byb = [], {}
    for ex in labeled:
        try:
            y = 1.0 if int(ex.get("label", 0)) == 1 else 0.0
        except (TypeError, ValueError):
            continue
        sid = F.match_subject(P, ex.get("subject_content", ""))
        bid = F.match_benchmark(P, ex.get("benchmark", ""))
        p = _base_predict(sid, bid)
        p_c = min(0.995, max(0.005, p))
        tgt = (y + SMOOTH) / (1.0 + 2.0 * SMOOTH)
        r = math.log(tgt / (1.0 - tgt)) - math.log(p_c / (1.0 - p_c))
        res.append(r)
        bkey = F.norm_bench(ex.get("benchmark", ""))
        byb.setdefault(bkey, []).append(r)
    if not res:
        out = (0.0, {})
    else:
        m = sum(res) / len(res)
        g = max(-G_CAP, min(G_CAP, m * min(1.0, len(res) / G_N)))
        bs = {}
        for b, v in byb.items():
            if len(v) >= 2:
                lo = sum(v) / len(v)
                bs[b] = max(-B_CAP,
                            min(B_CAP, lo * min(1.0, len(v) / B_N)))
        out = (g, bs)
    _ROUND.clear(); _ROUND[k] = out
    return out


def predict(input, labeled=None):
    try:
        sid = F.match_subject(P, input.get("subject_content", ""))
        bid = F.match_benchmark(P, input.get("benchmark", ""))
        p = _base_predict(sid, bid)
        if labeled:
            g, bs = _calib(labeled)
            bkey = F.norm_bench(input.get("benchmark", ""))
            # Apply shift in logit space.
            p_c = min(0.995, max(0.005, p))
            z = math.log(p_c / (1.0 - p_c))
            z += g + bs.get(bkey, 0.0)
            p = F.sigmoid(z)
        if not math.isfinite(p):
            p = 0.5
        return float(min(CLIP_HI, max(CLIP_LO, p)))
    except Exception:
        return 0.5
