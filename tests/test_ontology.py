"""Tests for ontology.py helpers — arousal/valence extensions."""
from __future__ import annotations

import pytest

from src.ontology import (
    get_arousal_valence_tags,
    get_quadrant,
    get_signals_in_quadrant,
    load_ontology,
)


def test_every_signal_has_arousal_and_valence(ontology: dict) -> None:
    """All 12 signals must carry arousal ∈ {high, low} and valence ∈ {positive, negative}."""
    tags = get_arousal_valence_tags(ontology)
    assert set(tags.keys()) == {
        "anxiety", "fear", "anger", "sadness", "surprise", "disgust",
        "contempt", "frustration", "confusion", "engagement", "joy", "boredom",
    }
    for sig, tag in tags.items():
        assert tag["arousal"] in {"high", "low"}, f"{sig}: arousal={tag['arousal']}"
        assert tag["valence"] in {"positive", "negative"}, f"{sig}: valence={tag['valence']}"


def test_circumplex_assignment_matches_spec(ontology: dict) -> None:
    """Spec-committed assignments for each signal."""
    tags = get_arousal_valence_tags(ontology)
    expected = {
        "fear":        ("high", "negative"),
        "anger":       ("high", "negative"),
        "anxiety":     ("high", "negative"),
        "frustration": ("high", "negative"),
        "joy":         ("high", "positive"),
        "surprise":    ("high", "positive"),
        "engagement":  ("low",  "positive"),
        "sadness":     ("low",  "negative"),
        "boredom":     ("low",  "negative"),
        "contempt":    ("low",  "negative"),
        "disgust":     ("low",  "negative"),
        "confusion":   ("low",  "negative"),
    }
    for sig, (ar, va) in expected.items():
        assert tags[sig] == {"arousal": ar, "valence": va}, f"{sig} mismatch"


def test_get_quadrant_returns_tuple(ontology: dict) -> None:
    assert get_quadrant(ontology, "joy") == ("high", "positive")
    assert get_quadrant(ontology, "sadness") == ("low", "negative")


def test_get_signals_in_quadrant(ontology: dict) -> None:
    high_pos = get_signals_in_quadrant(ontology, "high", "positive")
    assert set(high_pos) == {"joy", "surprise"}
    low_pos = get_signals_in_quadrant(ontology, "low", "positive")
    assert set(low_pos) == {"engagement"}
    high_neg = get_signals_in_quadrant(ontology, "high", "negative")
    assert set(high_neg) == {"fear", "anger", "anxiety", "frustration"}
    low_neg = get_signals_in_quadrant(ontology, "low", "negative")
    assert set(low_neg) == {"sadness", "boredom", "contempt", "disgust", "confusion"}
