"""Shared feature + inference logic for the amortized-IRT (v2) submission.

Single source of truth for the feature layout so the offline trainer
(train_v2.py) and the in-sandbox model.py build *byte-identical* inputs.

At test time this needs only: numpy + sentence-transformers (the platform's
own NCF/judge examples already use sentence-transformers, and the encoder is
declared in models.txt and pre-fetched). It does NOT import torch_measure or
torch — the tiny item-MLP forward and the IRT link are re-implemented in numpy
from the exported weights.

Amortized IRT (torch_measure.models.AmortizedIRT, pl=2/3):
    item_net: Linear -> ELU -> Linear -> ELU -> Linear   (dropout = identity at eval)
    b = out[...,0]
    a = exp(out[...,1])                       # pl >= 2
    c = sigmoid(out[...,2])                    # pl == 3 only
    P(correct) = c + (1 - c) * sigmoid(a * (theta - b))
"""

import json
import os
import re

import numpy as np

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


# --------------------------------------------------------------------------- #
# text normalization (subject / benchmark / condition keys)
# --------------------------------------------------------------------------- #
def norm_text(s):
    if s is None:
        return ""
    return _NON_ALNUM.sub(" ", str(s).lower()).strip()


def norm_cond(s):
    t = norm_text(s)
    return "none" if t in ("", "none", "null", "nan", "na") else t


def norm_bench(s):
    return norm_text(s)


# --------------------------------------------------------------------------- #
# item features = item-text embedding ONLY
#
# This is the organizers' vanilla AmortizedIRT design (PGE Stage-2a:
# text -> item params). Benchmark-identity one-hots are deliberately NOT fed
# to the item net: every scored benchmark is unseen at test, so an identity
# feature can only invite shortcut learning that fails to generalize. The
# benchmark -> domain map is used solely for calibration (see Artifacts).
# --------------------------------------------------------------------------- #
def assemble_features(text_emb, benchmark, condition, meta):
    """Return the L2-normalized item-text embedding as (D_text,) float32."""
    v = np.asarray(text_emb, dtype=np.float32).ravel()
    n = np.linalg.norm(v)
    return (v / n if n > 0 else v).astype(np.float32)


# --------------------------------------------------------------------------- #
# numpy item-MLP + IRT link
# --------------------------------------------------------------------------- #
def _elu(x):
    return np.where(x > 0, x, np.expm1(np.minimum(x, 0.0)))


def mlp_forward(feat, W):
    """feat: (..., embedding_dim). W: list of (weight, bias) for each Linear.

    Linear -> ELU -> ... -> Linear (no activation on the last layer).
    """
    x = np.atleast_2d(feat).astype(np.float64)
    n = len(W)
    for k, (w, b) in enumerate(W):
        x = x @ w.T + b
        if k < n - 1:
            x = _elu(x)
    return x  # (N, output_dim)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def irt_params_from_out(out, pl):
    b = out[:, 0]
    a = np.exp(np.clip(out[:, 1], -10.0, 10.0)) if pl >= 2 else np.ones_like(b)
    c = sigmoid(out[:, 2]) if pl == 3 else np.zeros_like(b)
    return b, a, c


def irt_prob(theta, b, a, c):
    return c + (1.0 - c) * sigmoid(a * (theta - b))


# --------------------------------------------------------------------------- #
# artifact loading + subject resolution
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
        self.eps = float(self.meta["calib"]["eps"])
        self.T = float(self.meta["calib"]["T"])
        self.dom_offset = self.meta["calib"].get("domain_offset", {})
        self.global_theta = float(np.mean(self.ability))
        self.subject_alias = self.meta["subject_alias"]          # norm -> idx
        self._disp = sorted(self.meta["subject_display"].items(),
                            key=lambda kv: len(kv[0]), reverse=True)  # (norm_name, idx)
        # Robust fallback table (used if the encoder / library is unavailable
        # at test time — hidden logs mean a silent crash = zero score).
        self.global_prior = float(self.meta.get("global_prior", 0.5))
        self.subject_prior = (npz["subject_prior"].astype(np.float64)
                              if "subject_prior" in npz.files else None)
        # Optional hybrid: v1 Rasch tables + blend weights (added post-hoc by
        # calibrate_hybrid.py). When present, predictions blend the empirical
        # subject/benchmark Rasch signal (strong when the benchmark is known)
        # with the amortized text-IRT (carries unseen benchmarks).
        v1 = self.meta.get("v1") or {}
        self.g_log = float(v1.get("g_log", 0.0))
        self.bench_logit = v1.get("bench_logit", {})            # normbench->logit
        self.subject_logit = (npz["subject_logit"].astype(np.float64)
                              if "subject_logit" in npz.files else None)
        self.hybrid = (self.meta.get("calib", {}) or {}).get("hybrid")

    def v1_terms(self, subject_content, benchmark):
        """Decomposed empirical Rasch pieces:

        (subject_ability_logit, benchmark_difficulty_offset, bench_known).
        Kept separate so the hybrid can weight pure subject ability (the
        single strongest signal in the realistic regime) independently of the
        benchmark term and the text-IRT.
        """
        i = self.subject_idx(subject_content)
        zs = (float(self.subject_logit[i])
              if (i is not None and self.subject_logit is not None)
              else self.g_log)
        bl = self.bench_logit.get(norm_bench(benchmark))
        return zs, (float(bl) - self.g_log if bl is not None else 0.0), bl is not None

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

    def fallback_prob(self, subject_content):
        """Per-subject prior (≈ per-subject-mean baseline) — always valid."""
        i = self.subject_idx(subject_content)
        if i is not None and self.subject_prior is not None:
            p = float(self.subject_prior[i])
        else:
            p = self.global_prior
        return float(np.clip(p, self.eps, 1.0 - self.eps))

    def subject_theta(self, subject_content):
        i = self.subject_idx(subject_content)
        return self.global_theta if i is None else float(self.ability[i])

    def primary_domain(self, benchmark):
        doms = self.meta["bench_domains"].get(norm_bench(benchmark), [])
        return doms[0] if doms else "none"


def terms(art, st_model, inp, text_emb=None):
    """IRT terms for one input: (theta, b, a, c, raw_logit z, domain).

    z = a*(theta-b) is the *uncalibrated* IRT logit; calibration and any
    adaptive-label offset are applied by the caller in logit space.
    """
    if text_emb is None:
        text_emb = st_model.encode(
            [str(inp.get("item_content", ""))],
            normalize_embeddings=True, show_progress_bar=False)[0]
    feat = assemble_features(text_emb, inp.get("benchmark", ""),
                             inp.get("condition", ""), art.meta)
    out = mlp_forward(feat, art.W)
    b, a, c = irt_params_from_out(out, art.pl)
    theta = art.subject_theta(inp.get("subject_content", ""))
    b0, a0, c0 = float(b[0]), float(a[0]), float(c[0])
    dom = art.primary_domain(inp.get("benchmark", ""))
    return theta, b0, a0, c0, a0 * (theta - b0), dom


def calibrated_prob(art, z, dom, extra_offset=0.0, guess_c=0.0):
    """Apply temperature + static (and optional adaptive) domain offset + clip."""
    z_cal = z / art.T + float(art.dom_offset.get(dom, 0.0)) + float(extra_offset)
    p = float(sigmoid(np.array([z_cal]))[0])
    if art.pl == 3:
        p = guess_c + (1.0 - guess_c) * p
    return float(np.clip(p, art.eps, 1.0 - art.eps))


def hybrid_prob(art, z_irt, dom, subject_content, benchmark,
                extra_offset=0.0, guess_c=0.0):
    """Blend empirical Rasch (subject + seen-benchmark) with text-IRT.

    Benchmark-known weights lean on the strong empirical signal; unseen-
    benchmark weights lean on the amortized text-IRT. Falls back to the pure
    IRT calibrated path if hybrid weights are absent.
    """
    if not art.hybrid:
        return calibrated_prob(art, z_irt, dom, extra_offset, guess_c)
    zs, boff, known = art.v1_terms(subject_content, benchmark)
    h = art.hybrid
    sfx = "k" if known else "u"
    ws, wb, wi = h[f"ws_{sfx}"], h[f"wb_{sfx}"], h[f"wi_{sfx}"]
    z = (ws * zs + wb * boff
         + wi * (z_irt / art.T + float(art.dom_offset.get(dom, 0.0)))
         + float(extra_offset))
    p = float(sigmoid(np.array([z]))[0])
    if art.pl == 3:
        p = guess_c + (1.0 - guess_c) * p
    return float(np.clip(p, art.eps, 1.0 - art.eps))
