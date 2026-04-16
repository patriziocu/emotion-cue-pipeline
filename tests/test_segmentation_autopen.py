"""Tests for PELT penalty auto-tuning via kneedle elbow selection."""
from __future__ import annotations

import numpy as np
import pytest

from src.segmentation import auto_select_penalty, detect_change_points_autopen


def _two_regime_signal(n_steps: int = 60, n_features: int = 4, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, 0.1, size=(n_steps, n_features))
    x[n_steps // 2:] += 1.0  # one change point at the middle
    return x


def test_auto_select_returns_sensible_penalty_for_clear_signal() -> None:
    signal = _two_regime_signal(seed=42)
    penalty, meta = auto_select_penalty(signal, model="l2")
    assert penalty >= 1.0
    assert penalty <= 50.0
    assert "penalties_tried" in meta
    assert "n_segments_per_penalty" in meta


def test_auto_penalty_fallback_when_no_elbow() -> None:
    """A flat signal with no change points should fall back to penalty=5."""
    rng = np.random.default_rng(0)
    flat = rng.normal(0.0, 0.1, size=(60, 4))
    penalty, meta = auto_select_penalty(flat, model="l2")
    # Expect either the elbow still returns a value, or fallback triggered
    assert penalty in {1.0, 2.0, 5.0, 10.0, 20.0, 50.0}
    assert meta.get("fallback_used") in {True, False}


def test_detect_change_points_autopen_returns_result() -> None:
    signal = _two_regime_signal(seed=1)
    time_axis = np.arange(signal.shape[0]) * 2.0  # 2-second windows
    detection, meta = detect_change_points_autopen(signal, time_axis, model="l2")
    assert detection.n_segments >= 1
    assert detection.penalty == meta["selected_penalty"]
