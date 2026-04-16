"""Russell-circumplex 3-level cascade classifier.

L1: arousal (high vs low)
L2: valence (positive vs negative) within the chosen arousal half
L3: specific signal within the chosen quadrant

Each decision is made by cosine similarity: at L1 we compare the observed
cue vector to the mean of the six signal profiles in each arousal half;
at L2 similarly for the three/three split within the half; at L3 we rank
the per-signal profiles within the quadrant and return top-2 scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .ontology import (
    build_signal_profile,
    get_arousal_valence_tags,
    get_signals_in_quadrant,
)


AROUSAL_LEVELS = ("high", "low")
VALENCE_LEVELS = ("positive", "negative")


@dataclass
class CascadeResult:
    arousal: str                              # "high" | "low"
    valence: str                              # "positive" | "negative"
    predicted_signal: str
    confidence: float
    top_2: list[tuple[str, float]]            # empty if singleton quadrant
    close_call: bool
    # Full per-signal scores for diagnostic use
    l3_scores: dict[str, float] = field(default_factory=dict)


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-9 or nb < 1e-9:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _mean_profile(profiles: dict[str, np.ndarray], signals: list[str]) -> np.ndarray:
    return np.mean([profiles[s] for s in signals], axis=0)


def classify_flat(
    cue_vector: np.ndarray, ontology: dict,
) -> CascadeResult:
    """Flat 12-way cosine classifier — baseline for ablation."""
    profiles = build_signal_profile(ontology)
    scores = {s: _cosine(cue_vector, p) for s, p in profiles.items()}
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top1, top2 = ranked[0], ranked[1]
    tags = get_arousal_valence_tags(ontology)
    return CascadeResult(
        arousal=tags[top1[0]]["arousal"],
        valence=tags[top1[0]]["valence"],
        predicted_signal=top1[0],
        confidence=top1[1],
        top_2=[top1, top2],
        close_call=False,  # flat has no cascade-aware close-call
        l3_scores=scores,
    )


def classify_cascade(
    cue_vector: np.ndarray,
    ontology: dict,
    close_call_delta: float = 0.05,
) -> CascadeResult:
    """3-level circumplex cascade."""
    profiles = build_signal_profile(ontology)

    # L1: arousal
    arousal_scores = {
        level: _cosine(
            cue_vector,
            _mean_profile(
                profiles,
                [s for s, t in get_arousal_valence_tags(ontology).items() if t["arousal"] == level],
            ),
        )
        for level in AROUSAL_LEVELS
    }
    chosen_arousal = max(arousal_scores, key=arousal_scores.get)

    # L2: valence within the chosen arousal half
    valence_scores = {}
    for va in VALENCE_LEVELS:
        members = get_signals_in_quadrant(ontology, chosen_arousal, va)
        if not members:
            valence_scores[va] = -1.0
            continue
        valence_scores[va] = _cosine(cue_vector, _mean_profile(profiles, members))
    chosen_valence = max(valence_scores, key=valence_scores.get)

    # L3: specific signal within the quadrant
    quadrant_members = get_signals_in_quadrant(ontology, chosen_arousal, chosen_valence)
    l3_scores = {s: _cosine(cue_vector, profiles[s]) for s in quadrant_members}
    ranked = sorted(l3_scores.items(), key=lambda kv: kv[1], reverse=True)

    if len(ranked) == 1:
        top = ranked[0]
        return CascadeResult(
            arousal=chosen_arousal,
            valence=chosen_valence,
            predicted_signal=top[0],
            confidence=top[1],
            top_2=[],
            close_call=False,
            l3_scores=l3_scores,
        )

    top1, top2 = ranked[0], ranked[1]
    close = (top1[1] - top2[1]) < close_call_delta
    return CascadeResult(
        arousal=chosen_arousal,
        valence=chosen_valence,
        predicted_signal=top1[0],
        confidence=top1[1],
        top_2=[top1, top2],
        close_call=close,
        l3_scores=l3_scores,
    )
