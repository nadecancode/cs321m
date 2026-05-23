"""Required Codabench entry point (v2): predict(input, labeled=None) -> float.

v2 = the organizers' amortized 2PL IRT (torch_measure.AmortizedIRT), the
intended PGE pipeline from arXiv:2503.13335:

    theta_subject : free ability, looked up (every test subject is seen)
    b, a          : item params predicted from MiniLM(item_text) by a small MLP
    P(correct)    = sigmoid( a * (theta - b) )   (pl=2)

then temperature + per-domain calibration, an optional adaptive-label
per-domain logit offset, and a metric-tuned probability clip.

ROBUSTNESS (the rules say hidden-eval logs never reveal whether a submission
crashed — a silent failure = zero score). So every layer degrades instead of
raising: if sentence-transformers / numpy is missing from the base image, or
the encoder errors, predict() falls back to a baked per-subject prior
(~per-subject-mean baseline), and as a last resort returns 0.5. It never
raises and never returns a non-float.
"""

import math

_OK = True
try:
    import featurelib_v2 as FL
    ART = FL.Artifacts()
except Exception:                       # missing dep / bad artifact
    _OK = False

_ST = None
_ST_FAIL = False
CAL_MIN = 6
CAL_KAPPA = 12.0
CAL_CLIP = 1.2
_CACHE = {}


def _encoder():
    global _ST, _ST_FAIL
    if _ST is None and not _ST_FAIL:
        try:
            from sentence_transformers import SentenceTransformer
            _ST = SentenceTransformer(ART.meta["st_model"], device="cpu")
        except Exception:
            _ST_FAIL = True
    return _ST


def _sig(labeled):
    return (len(labeled), id(labeled),
            labeled[0].get("label") if labeled else None,
            labeled[-1].get("label") if labeled else None)


def _adaptive_offsets(labeled):
    by_dom = {}
    for d in labeled:
        try:
            y = int(d["label"])
        except (KeyError, TypeError, ValueError):
            continue
        if y not in (0, 1):
            continue
        try:
            _, _, _, _, z, dom = FL.terms(ART, _encoder(), d)
        except Exception:
            continue
        by_dom.setdefault(dom, []).append((y, z))
    off = {}
    for dom, rows in by_dom.items():
        n = len(rows)
        if n < CAL_MIN:
            continue
        ybar = min(max(sum(r[0] for r in rows) / n, 0.02), 0.98)
        pbar = min(max(sum(float(FL.sigmoid(r[1] / ART.T)) for r in rows) / n,
                       0.02), 0.98)
        raw = math.log(ybar / (1 - ybar)) - math.log(pbar / (1 - pbar))
        w = n / (n + CAL_KAPPA)
        off[dom] = max(-CAL_CLIP, min(CAL_CLIP, w * raw))
    return off


def predict(input, labeled=None):
    """Return P(subject passes item) as a native float in (0, 1). Never raises."""
    if not _OK:
        return 0.5
    try:
        st = _encoder()
        if st is None:
            return ART.fallback_prob(input.get("subject_content", ""))
        theta, b, a, c, z, dom = FL.terms(ART, st, input)

        extra = 0.0
        if labeled:
            s = _sig(labeled)
            cal = _CACHE.get(s)
            if cal is None:
                cal = _adaptive_offsets(labeled)
                _CACHE.clear()            # only this round's offsets are valid
                _CACHE[s] = cal
            extra = cal.get(dom, 0.0)

        return FL.hybrid_prob(ART, z, dom,
                              input.get("subject_content", ""),
                              input.get("benchmark", ""),
                              extra_offset=extra, guess_c=c)
    except Exception:
        try:
            return ART.fallback_prob(input.get("subject_content", ""))
        except Exception:
            return 0.5
