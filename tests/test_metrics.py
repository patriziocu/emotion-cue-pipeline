"""Tests for boundary F1, segment accuracy, and bootstrap CIs."""
from __future__ import annotations

import numpy as np
import pytest

from src.metrics import (
    boundary_f1,
    bootstrap_ci,
    mcnemar_p_value,
    segment_accuracy,
)


def test_boundary_f1_perfect_match() -> None:
    gt = [10.0, 20.0, 30.0]
    pred = [10.0, 20.0, 30.0]
    f1, meta = boundary_f1(pred, gt, tolerance_s=2.0)
    assert f1 == pytest.approx(1.0)
    assert meta["true_positives"] == 3


def test_boundary_f1_zero_match() -> None:
    gt = [10.0, 20.0]
    pred = [100.0]
    f1, _ = boundary_f1(pred, gt, tolerance_s=2.0)
    assert f1 == pytest.approx(0.0)


def test_boundary_f1_partial_match() -> None:
    gt = [10.0, 20.0, 30.0]
    pred = [10.5, 25.0, 30.5]  # first and third match, middle doesn't
    f1, meta = boundary_f1(pred, gt, tolerance_s=2.0)
    # TP=2, FP=1, FN=1; precision=2/3, recall=2/3, F1=2/3
    assert f1 == pytest.approx(2 / 3)


def test_segment_accuracy_basic() -> None:
    # Two ground-truth segments [0,10] engagement, [10,20] anxiety
    gt_segments = [(0.0, 10.0, "engagement"), (10.0, 20.0, "anxiety")]
    pred_segments = [(0.0, 9.0, "engagement"), (9.0, 20.0, "anxiety")]
    acc = segment_accuracy(pred_segments, gt_segments)
    assert acc == pytest.approx(1.0)


def test_segment_accuracy_misclassification() -> None:
    gt_segments = [(0.0, 10.0, "engagement"), (10.0, 20.0, "anxiety")]
    pred_segments = [(0.0, 20.0, "engagement")]  # wins only first by overlap
    acc = segment_accuracy(pred_segments, gt_segments)
    assert acc == pytest.approx(0.5)


def test_bootstrap_ci_returns_interval() -> None:
    rng = np.random.default_rng(0)
    data = rng.normal(0.7, 0.05, size=100)
    lo, hi = bootstrap_ci(data, n_resamples=2000, seed=0)
    assert lo < 0.7 < hi
    assert 0 < lo < hi < 1


def test_mcnemar_p_value_identical_classifiers_is_large() -> None:
    # Both classifiers right/wrong on same cases -> no discordance -> p ≈ 1
    a = [1, 1, 0, 0, 1]
    b = [1, 1, 0, 0, 1]
    p = mcnemar_p_value(a, b)
    assert p == 1.0  # exact McNemar returns 1.0 when no discordance


def test_mcnemar_p_value_asymmetric_discordance_is_small() -> None:
    # Classifier a is right on every case; classifier b is wrong on every case.
    # All 30 pairs are discordant in the same direction -> tiny p-value under H0.
    a = [1] * 30
    b = [0] * 30
    p = mcnemar_p_value(a, b)
    assert p < 0.01
