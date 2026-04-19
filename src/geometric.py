"""Geometric (Mahalanobis-family) classifier over the cue ontology.

A weighted single-prototype scorer that uses three ontology-derived
structural elements on top of the same primary/secondary prototype the
cosine classifier in `ontology.py` already builds:

    1. Precision weighting — primary cues count more than secondary cues
       more than 'other' cues in the distance metric.
    2. Asymmetric missing-vs-spurious cost — under-activating an expected
       cue (`x_i < mu_i`) is penalised by `beta`; over-activating
       (`x_i > mu_i`) by `alpha`. Typical choice: beta > alpha, so missing
       a primary cue costs more than mild background noise.
    3. Primary-cue coverage — multiply the Gaussian-kernel score by
       `coverage^gamma`, where coverage is the fraction of the signal's
       primary cues that are above threshold `tau`.

The final score is

    S(x, s) = coverage(x, s)^gamma * exp(-0.5 * d_s^2(x, mu_s))

where

    d_s^2(x, mu_s) = sum_i  w_i(x_i, mu_i,s) * lambda_i(s) * (x_hat_i - mu_hat_i,s)^2

    x_hat     = x / ||x||_2
    mu_hat_s  = mu_s / ||mu_s||_2

    w_i = beta   if x_hat_i <  mu_hat_i,s
        = alpha  if x_hat_i >= mu_hat_i,s

    lambda_i(s) = lambda_primary   if cue i is primary   for signal s
                = lambda_secondary if cue i is secondary for signal s
                = lambda_other     otherwise.

The L2 normalization is what makes the alpha=beta=1, lambda=1 degenerate
case equivalent to cosine similarity: under unit-norm vectors,
``||x_hat - mu_hat||^2 = 2 - 2*cos(x, mu)``, so the kernel is monotone in
cosine similarity and the argmax matches the cosine classifier.
Coverage is computed on the raw (un-normalized) x because tau is an
absolute activation threshold, not a direction.

Degenerate cases the ablations exercise:

    gamma = 0, alpha = beta = 1, lambda_primary = lambda_secondary = lambda_other = 1
        -> plain Gaussian-kernel classifier over the same prototype the
           cosine classifier uses (cosine-equivalent for tie-breaking).

    gamma = 0, lambda structured (4 / 1 / 0.25), alpha = beta = 1
        -> precision-weighted Mahalanobis with a diagonal inverse covariance.

    gamma = 0, lambda structured, alpha = 0.5, beta = 2.0
        -> adds asymmetric cost.

    gamma = 1, lambda structured, alpha = 0.5, beta = 2.0
        -> the full proposal used as the notebook headline.

No LLM calls, no training, deterministic.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from .ontology import (
    build_signal_profile,
    get_flat_cue_list,
    get_signal_names,
)


# ---------------------------------------------------------------------------
# Precision / primary-cue helpers
# ---------------------------------------------------------------------------

def derive_precision_vector(
    signal: str,
    ontology: dict,
    lambda_primary: float = 4.0,
    lambda_secondary: float = 1.0,
    lambda_other: float = 0.25,
) -> np.ndarray:
    """Return a length-36 vector of per-cue precision weights for `signal`.

    Cues in the signal's `primary_cues` list get `lambda_primary`, cues in
    `secondary_cues` get `lambda_secondary`, all remaining cues get
    `lambda_other`. The ordering is the canonical 36-dim ordering given
    by `get_flat_cue_list(ontology)`.
    """
    sig = ontology["signals"][signal]
    cue_list = get_flat_cue_list(ontology)
    cue_to_idx = {c: i for i, c in enumerate(cue_list)}

    primary = set(sig.get("primary_cues", []))
    secondary = set(sig.get("secondary_cues", []))

    lambdas = np.full(len(cue_list), lambda_other, dtype=float)
    for c in primary:
        if c in cue_to_idx:
            lambdas[cue_to_idx[c]] = lambda_primary
    for c in secondary:
        if c in cue_to_idx:
            # secondary only applies if not already primary (primary wins)
            if c not in primary:
                lambdas[cue_to_idx[c]] = lambda_secondary
    return lambdas


def primary_cue_indices(signal: str, ontology: dict) -> list[int]:
    """Return indices (in canonical 36-dim ordering) of primary cues for `signal`."""
    sig = ontology["signals"][signal]
    cue_list = get_flat_cue_list(ontology)
    cue_to_idx = {c: i for i, c in enumerate(cue_list)}
    return [cue_to_idx[c] for c in sig.get("primary_cues", []) if c in cue_to_idx]


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

def _vec_from_case(x: np.ndarray | dict[str, float], cue_list: list[str]) -> np.ndarray:
    """Accept either a dict (cue_name -> float) or an ndarray and return an ndarray
    of length len(cue_list) in canonical order."""
    if isinstance(x, np.ndarray):
        if x.shape[0] != len(cue_list):
            raise ValueError(
                f"cue vector of length {x.shape[0]} does not match ontology "
                f"dimension {len(cue_list)}"
            )
        return x
    return np.array([float(x.get(c, 0.0)) for c in cue_list], dtype=float)


def geometric_score(
    x: np.ndarray | dict[str, float],
    signal: str,
    ontology: dict,
    *,
    alpha: float = 0.5,
    beta: float = 2.0,
    gamma: float = 1.0,
    tau: float = 0.3,
    lambda_primary: float = 4.0,
    lambda_secondary: float = 1.0,
    lambda_other: float = 0.25,
    profiles: dict[str, np.ndarray] | None = None,
) -> float:
    """Score observed cue vector `x` against `signal`.

    Returns ``coverage(x, signal)^gamma * exp(-0.5 * d^2(x, mu_signal))``.

    Parameters
    ----------
    x : array-like or dict
        36-dim cue activation vector, either as a numpy array in canonical
        order or as a dict keyed by cue name (missing keys default to 0.0).
    signal : str
        Target signal name.
    ontology : dict
        The loaded ontology.
    alpha, beta : float
        Asymmetric cost weights. `beta` multiplies (x - mu)^2 when x < mu
        (missing cue); `alpha` when x >= mu (spurious cue or over-activation).
    gamma : float
        Exponent on the primary-cue coverage term. gamma=0 disables it.
    tau : float
        Activation threshold for the coverage term; a primary cue counts
        toward coverage if `x_i > tau`.
    lambda_primary, lambda_secondary, lambda_other : float
        Precision weights per cue class.
    profiles : dict, optional
        Pre-computed ``build_signal_profile(ontology)`` result; pass in for
        speed if scoring many times.
    """
    cue_list = get_flat_cue_list(ontology)
    x_vec = _vec_from_case(x, cue_list)

    if profiles is None:
        profiles = build_signal_profile(ontology)
    mu = profiles[signal]

    lambdas = derive_precision_vector(
        signal, ontology,
        lambda_primary=lambda_primary,
        lambda_secondary=lambda_secondary,
        lambda_other=lambda_other,
    )

    # L2-normalize both x and mu so that the alpha=beta=1, lambda=1 degenerate
    # case is argmax-equivalent to the cosine classifier in ontology.py.
    x_norm = float(np.linalg.norm(x_vec))
    mu_norm = float(np.linalg.norm(mu))
    if x_norm < 1e-9 or mu_norm < 1e-9:
        return 0.0
    x_hat = x_vec / x_norm
    mu_hat = mu / mu_norm

    diff = x_hat - mu_hat
    # Asymmetry: missing (x_hat < mu_hat) -> beta; spurious / over -> alpha.
    asym = np.where(diff < 0.0, beta, alpha)

    d_sq = float(np.sum(asym * lambdas * diff * diff))
    kernel = float(np.exp(-0.5 * d_sq))

    if gamma == 0.0:
        return kernel

    prim_idx = primary_cue_indices(signal, ontology)
    if len(prim_idx) == 0:
        coverage = 1.0
    else:
        coverage = float(np.mean(x_vec[prim_idx] > tau))
    # guard 0^0 = 1 and 0 * kernel = 0
    if coverage == 0.0 and gamma > 0.0:
        cov_term = 0.0
    else:
        cov_term = coverage ** gamma
    return cov_term * kernel


def geometric_classify(
    x: np.ndarray | dict[str, float],
    ontology: dict,
    *,
    alpha: float = 0.5,
    beta: float = 2.0,
    gamma: float = 1.0,
    tau: float = 0.3,
    lambda_primary: float = 4.0,
    lambda_secondary: float = 1.0,
    lambda_other: float = 0.25,
    profiles: dict[str, np.ndarray] | None = None,
) -> tuple[str, dict[str, float]]:
    """Return (argmax signal, per-signal score dict) for cue vector `x`.

    Deterministic; ties are broken by `get_signal_names(ontology)` order
    (alphabetical, via ``sorted``).
    """
    cue_list = get_flat_cue_list(ontology)
    x_vec = _vec_from_case(x, cue_list)

    if profiles is None:
        profiles = build_signal_profile(ontology)

    signals = get_signal_names(ontology)
    scores: dict[str, float] = {}
    for s in signals:
        scores[s] = geometric_score(
            x_vec, s, ontology,
            alpha=alpha, beta=beta, gamma=gamma, tau=tau,
            lambda_primary=lambda_primary,
            lambda_secondary=lambda_secondary,
            lambda_other=lambda_other,
            profiles=profiles,
        )
    # argmax with deterministic tie-break (alphabetical, which is the order of signals)
    best = max(signals, key=lambda s: (scores[s], -signals.index(s)))
    return best, scores


# ---------------------------------------------------------------------------
# Named ablation presets
# ---------------------------------------------------------------------------

ABLATIONS: dict[str, dict[str, float]] = {
    # A0 — Cosine-equivalent sanity check. gamma=0, uniform precision, no asymmetry.
    "A0": dict(gamma=0.0, alpha=1.0, beta=1.0,
               lambda_primary=1.0, lambda_secondary=1.0, lambda_other=1.0),
    # A1 — Precision only.
    "A1": dict(gamma=0.0, alpha=1.0, beta=1.0,
               lambda_primary=4.0, lambda_secondary=1.0, lambda_other=0.25),
    # A2 — Precision + asymmetry.
    "A2": dict(gamma=0.0, alpha=0.5, beta=2.0,
               lambda_primary=4.0, lambda_secondary=1.0, lambda_other=0.25),
    # A3 — Full proposal (coverage + precision + asymmetry).
    "A3": dict(gamma=1.0, alpha=0.5, beta=2.0,
               lambda_primary=4.0, lambda_secondary=1.0, lambda_other=0.25),
}


def classify_with_ablation(
    x: np.ndarray | dict[str, float],
    ontology: dict,
    ablation: str,
    *,
    tau: float = 0.3,
    profiles: dict[str, np.ndarray] | None = None,
    **overrides: Any,
) -> tuple[str, dict[str, float]]:
    """Shorthand to call `geometric_classify` with a named ablation preset."""
    if ablation not in ABLATIONS:
        raise KeyError(
            f"unknown ablation {ablation!r}; choose from {sorted(ABLATIONS)}"
        )
    kwargs = dict(ABLATIONS[ablation])
    kwargs.update(overrides)
    return geometric_classify(
        x, ontology, tau=tau, profiles=profiles, **kwargs,
    )
