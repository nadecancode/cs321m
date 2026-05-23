"""Required Codabench entry point (v3): predict(input, labeled=None) -> float.

Same amortized 2PL IRT + hybrid as v2, but dependency profile == v1 (numpy +
stdlib only, NO models.txt, NO torch/transformers/sentence-transformers, NO
network). v1 ran cleanly on the platform and scored -0.67; v2 stalled at
"Preparing" (models.txt pre-fetch) / risked a silent timeout. v3 keeps the
stronger model while removing every failure mode that bit v2:

  * pure-numpy hashed-ngram item encoder -> no model download, no heavy
    import, ~ms for the whole round (no per-item LLM forward);
  * everything loaded at module scope (one-time, cheap);
  * defensive: any error -> baked per-subject prior -> 0.5. Never raises,
    never returns a non-float (hidden eval logs never reveal a crash).
"""

_OK = True
try:
    import featurelib_v3 as FL
    ART = FL.Artifacts()
except Exception:
    _OK = False

import math

CAL_MIN = 6
CAL_KAPPA = 12.0
CAL_CLIP = 1.2
_CACHE = {}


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
            _, _, _, _, z, dom = FL.terms(ART, d)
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
        off[dom] = max(-CAL_CLIP, min(CAL_CLIP, n / (n + CAL_KAPPA) * raw))
    return off


def predict(input, labeled=None):
    """P(subject passes item) as a native float in (0,1). Never raises."""
    if not _OK:
        return 0.5
    try:
        theta, b, a, c, z, dom = FL.terms(ART, input)
        extra = 0.0
        if labeled:
            s = _sig(labeled)
            cal = _CACHE.get(s)
            if cal is None:
                cal = _adaptive_offsets(labeled)
                _CACHE.clear()
                _CACHE[s] = cal
            extra = cal.get(dom, 0.0)
        return FL.hybrid_prob(ART, z, dom, input.get("subject_content", ""),
                              input.get("benchmark", ""),
                              extra_offset=extra, guess_c=c)
    except Exception:
        try:
            return ART.fallback_prob(input.get("subject_content", ""))
        except Exception:
            return 0.5
