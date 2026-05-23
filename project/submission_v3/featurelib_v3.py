"""Shared, dependency-light logic for v3 (numpy + stdlib ONLY).

v3 = same amortized 2PL IRT + hybrid as v2, but the item-text encoder is a
deterministic pure-numpy hashed n-gram featurizer instead of a sentence
transformer. Rationale: on Codabench, v2 stalled at "Preparing" (models.txt
pre-fetch) and risked a per-round timeout (unbatched MiniLM x 5000) with no
error logs. v1 (numpy/stdlib, no models.txt) ran fine and scored -0.67. The
content signal is modest either way (per-subject ability dominates), so the
robust engineering choice is a fast, baked, deterministic encoder with the
exact dependency profile that already works.

NO models.txt, NO torch / transformers / sentence-transformers, NO network.
The hash featurizer is byte-identical offline (training) and in-sandbox
because it is a pure function of the text via hashlib (Python's builtin hash
is salted and unsafe across processes — md5 is used instead).
"""

import hashlib
import json
import math
import os
import re

import numpy as np

# --------------------------------------------------------------------------- #
# deterministic hashed n-gram featurizer  (identical train & test)
# --------------------------------------------------------------------------- #
HASH_DIM = 4096
N_EXTRA = 8
FEAT_DIM = HASH_DIM + N_EXTRA

_WORD = re.compile(r"[a-z0-9]+|[+\-*/=<>(){}\[\]^%]")
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_MCQ = re.compile(r"\bA\)|\bB\)|\boption|\bchoices?\b")
_MATH = re.compile(r"\\\(|\\\[|\$|\\frac|\\sum|\\int|theorem|prove|lemma")


def _tokens(s):
    w = _WORD.findall(s)
    grams = list(w)
    grams += [w[i] + "_" + w[i + 1] for i in range(len(w) - 1)]      # word bigrams
    sq = re.sub(r"\s+", "", s)[:4000]
    grams += [sq[i:i + 4] for i in range(0, max(0, len(sq) - 3), 2)]  # char 4-gram
    return grams


def _h(t):
    return int.from_bytes(hashlib.md5(t.encode("utf-8", "ignore")).digest()[:8],
                          "little")


def hash_features(text):
    """Pure-numpy signed feature hashing + surface difficulty stats."""
    s = str(text or "").lower()
    v = np.zeros(FEAT_DIM, dtype=np.float64)
    for g in _tokens(s):
        hh = _h(g)
        v[hh % HASH_DIM] += 1.0 if (hh >> 20) & 1 else -1.0
    n = np.linalg.norm(v[:HASH_DIM])
    if n > 0:
        v[:HASH_DIM] /= n
    L = max(1, len(s))
    nw = len(_WORD.findall(s))
    v[HASH_DIM + 0] = math.log1p(len(s))
    v[HASH_DIM + 1] = sum(c.isdigit() for c in s) / L
    v[HASH_DIM + 2] = sum(c in "+-*/=<>(){}[]^%" for c in s) / L
    v[HASH_DIM + 3] = 1.0 if "```" in s else 0.0
    v[HASH_DIM + 4] = 1.0 if _MCQ.search(s) else 0.0
    v[HASH_DIM + 5] = s.count("?") / L * 100.0
    v[HASH_DIM + 6] = math.log1p(nw)
    v[HASH_DIM + 7] = 1.0 if _MATH.search(s) else 0.0
    return v.astype(np.float32)


# --------------------------------------------------------------------------- #
# text normalization (subject / benchmark keys)
# --------------------------------------------------------------------------- #
def norm_text(s):
    return "" if s is None else _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_bench(s):
    return norm_text(s)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


# --------------------------------------------------------------------------- #
# numpy MLP (Linear -> ELU -> ... -> Linear) + 2PL link
# --------------------------------------------------------------------------- #
def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def mlp_forward(feat, W):
    x = np.atleast_2d(feat).astype(np.float64)
    for k, (w, b) in enumerate(W):
        x = x @ w.T + b
        if k < len(W) - 1:
            x = _elu(x)
    return x


def irt_params_from_out(out, pl):
    b = out[:, 0]
    a = np.exp(np.clip(out[:, 1], -10.0, 10.0)) if pl >= 2 else np.ones_like(b)
    c = sigmoid(out[:, 2]) if pl == 3 else np.zeros_like(b)
    return b, a, c


# --------------------------------------------------------------------------- #
# artifacts + resolution + prediction (mirrors featurelib_v2)
# --------------------------------------------------------------------------- #
class Artifacts:
    def __init__(self, base=None):
        base = base or os.path.dirname(os.path.abspath(__file__))
        npz = np.load(os.path.join(base, "irt_params.npz"))
        self.ability = npz["ability"].astype(np.float64)
        nL = int(npz["n_linears"])
        self.W = [(npz[f"W{k}"].astype(np.float64), npz[f"b{k}"].astype(np.float64))
                  for k in range(nL)]
        with open(os.path.join(base, "irt_meta.json"), encoding="utf-8") as fh:
            self.meta = json.load(fh)
        self.pl = int(self.meta["pl"])
        cal = self.meta.get("calib", {})
        self.eps = float(cal.get("eps", 0.01))
        self.T = float(cal.get("T", 1.0))
        self.dom_offset = cal.get("domain_offset", {})
        self.hybrid = cal.get("hybrid")
        self.global_theta = float(np.mean(self.ability))
        self.subject_alias = self.meta["subject_alias"]
        self._disp = sorted(self.meta["subject_display"].items(),
                            key=lambda kv: len(kv[0]), reverse=True)
        self.global_prior = float(self.meta.get("global_prior", 0.5))
        self.subject_prior = (npz["subject_prior"].astype(np.float64)
                              if "subject_prior" in npz.files else None)
        v1 = self.meta.get("v1") or {}
        self.g_log = float(v1.get("g_log", 0.0))
        self.bench_logit = v1.get("bench_logit", {})
        self.subject_logit = (npz["subject_logit"].astype(np.float64)
                              if "subject_logit" in npz.files else None)

    def subject_idx(self, subject_content):
        t = norm_text(subject_content)
        if not t:
            return None
        idx = self.subject_alias.get(t)
        if idx is None:
            padded = " " + t + " "
            for dn, j in self._disp:
                if len(dn) >= 4 and (" " + dn + " ") in padded:
                    idx = j
                    break
        return None if idx is None else int(idx)

    def subject_theta(self, sc):
        i = self.subject_idx(sc)
        return self.global_theta if i is None else float(self.ability[i])

    def v1_terms(self, subject_content, benchmark):
        i = self.subject_idx(subject_content)
        zs = (float(self.subject_logit[i])
              if (i is not None and self.subject_logit is not None)
              else self.g_log)
        bl = self.bench_logit.get(norm_bench(benchmark))
        return zs, (float(bl) - self.g_log if bl is not None else 0.0), bl is not None

    def primary_domain(self, benchmark):
        d = self.meta.get("bench_domains", {}).get(norm_bench(benchmark), [])
        return d[0] if d else "none"

    def fallback_prob(self, subject_content):
        i = self.subject_idx(subject_content)
        p = (float(self.subject_prior[i])
             if (i is not None and self.subject_prior is not None)
             else self.global_prior)
        return float(np.clip(p, self.eps, 1.0 - self.eps))


def terms(art, inp, feat=None):
    if feat is None:
        feat = hash_features(inp.get("item_content", ""))
    out = mlp_forward(feat, art.W)
    b, a, c = irt_params_from_out(out, art.pl)
    theta = art.subject_theta(inp.get("subject_content", ""))
    b0, a0, c0 = float(b[0]), float(a[0]), float(c[0])
    dom = art.primary_domain(inp.get("benchmark", ""))
    return theta, b0, a0, c0, a0 * (theta - b0), dom


def hybrid_prob(art, z_irt, dom, subject_content, benchmark,
                extra_offset=0.0, guess_c=0.0):
    base = z_irt / art.T + float(art.dom_offset.get(dom, 0.0))
    if not art.hybrid:
        p = float(sigmoid(np.array([base + extra_offset]))[0])
    else:
        zs, boff, known = art.v1_terms(subject_content, benchmark)
        h = art.hybrid
        sfx = "k" if known else "u"
        ws, wb, wi = h[f"ws_{sfx}"], h[f"wb_{sfx}"], h[f"wi_{sfx}"]
        z = ws * zs + wb * boff + wi * base + float(extra_offset)
        p = float(sigmoid(np.array([z]))[0])
    if art.pl == 3:
        p = guess_c + (1.0 - guess_c) * p
    return float(np.clip(p, art.eps, 1.0 - art.eps))
