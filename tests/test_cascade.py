"""Tests for the Russell-circumplex cascade classifier."""
from __future__ import annotations

import numpy as np
import pytest

from src.cascade import (
    CascadeResult,
    classify_cascade,
    classify_flat,
)
from src.ontology import build_signal_profile, get_cue_index


def test_flat_returns_top1_signal(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    # Use the joy profile itself as the "observation"
    vec = profiles["joy"].copy()
    res = classify_flat(vec, ontology)
    assert res.predicted_signal == "joy"


def test_cascade_routes_to_correct_quadrant_joy(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = profiles["joy"].copy()
    res = classify_cascade(vec, ontology)
    assert res.arousal == "high"
    assert res.valence == "positive"
    assert res.predicted_signal == "joy"


def test_cascade_routes_to_correct_quadrant_sadness(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = profiles["sadness"].copy()
    res = classify_cascade(vec, ontology)
    assert res.arousal == "low"
    assert res.valence == "negative"
    assert res.predicted_signal == "sadness"


def test_cascade_singleton_quadrant_skips_l3(ontology: dict) -> None:
    """Low-arousal positive has only engagement — L3 top_2 should be empty.

    Engagement's ontology profile is intentionally arousal-ambiguous (its
    secondary cues overlap with high-arousal signals like joy/surprise), so
    we suppress those crossover cues to force L1 routing to the low half.
    """
    profiles = build_signal_profile(ontology)
    cue_idx = get_cue_index(ontology)
    vec = profiles["engagement"].copy()
    for cue in ("brow_raise", "eye_widening", "pitch_elevation", "speech_rate_increase"):
        vec[cue_idx[cue]] = 0.1
    res = classify_cascade(vec, ontology)
    assert res.predicted_signal == "engagement"
    assert res.top_2 == []  # singleton quadrant
    assert res.close_call is False


def test_cascade_flags_close_call_on_ambiguous_vector(ontology: dict) -> None:
    """A vector equidistant between two in-quadrant signals triggers close_call."""
    profiles = build_signal_profile(ontology)
    # Anxiety/fear both high-arousal negative and share cues
    vec = 0.5 * profiles["anxiety"] + 0.5 * profiles["fear"]
    res = classify_cascade(vec, ontology, close_call_delta=0.1)
    assert res.arousal == "high"
    assert res.valence == "negative"
    assert res.close_call is True
    assert len(res.top_2) == 2


def test_cascade_does_not_flag_close_call_on_clear_vector(ontology: dict) -> None:
    profiles = build_signal_profile(ontology)
    vec = profiles["joy"].copy()
    res = classify_cascade(vec, ontology, close_call_delta=0.05)
    # Joy vs surprise: clear winner on primary cues like lip_corner_pull_up
    assert res.close_call is False
