"""Metrics for boundary detection + segment classification, plus stats utilities."""
from __future__ import annotations

from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
# Boundary F1 at tolerance
# ---------------------------------------------------------------------------

def boundary_f1(
    predicted: Sequence[float],
    ground_truth: Sequence[float],
    tolerance_s: float = 2.0,
) -> tuple[float, dict]:
    """Boundary F1 with greedy nearest-neighbor matching within a tolerance.

    Each GT boundary matches at most one predicted boundary, and vice versa.
    Greedy by ascending distance.
    """
    gt = list(ground_truth)
    pr = list(predicted)

    if not gt and not pr:
        return 1.0, {"true_positives": 0, "false_positives": 0, "false_negatives": 0}
    if not pr:
        return 0.0, {"true_positives": 0, "false_positives": 0, "false_negatives": len(gt)}
    if not gt:
        return 0.0, {"true_positives": 0, "false_positives": len(pr), "false_negatives": 0}

    pairs = []
    for i, p in enumerate(pr):
        for j, g in enumerate(gt):
            d = abs(p - g)
            if d <= tolerance_s:
                pairs.append((d, i, j))
    pairs.sort()

    used_pred: set[int] = set()
    used_gt: set[int] = set()
    for _, i, j in pairs:
        if i in used_pred or j in used_gt:
            continue
        used_pred.add(i)
        used_gt.add(j)

    tp = len(used_pred)
    fp = len(pr) - tp
    fn = len(gt) - tp
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return f1, {"true_positives": tp, "false_positives": fp, "false_negatives": fn}


# ---------------------------------------------------------------------------
# Segment accuracy (overlap-based label assignment)
# ---------------------------------------------------------------------------

def segment_accuracy(
    predicted: Sequence[tuple[float, float, str]],
    ground_truth: Sequence[tuple[float, float, str]],
) -> float:
    """Assign each GT segment the label of the predicted segment with max overlap.

    Return fraction of GT segments whose assigned label matches their true label.
    """
    if not ground_truth:
        return 0.0
    n_correct = 0
    for g_start, g_end, g_label in ground_truth:
        best_overlap = -1.0
        best_label = None
        for p_start, p_end, p_label in predicted:
            ov = max(0.0, min(p_end, g_end) - max(p_start, g_start))
            if ov > best_overlap:
                best_overlap = ov
                best_label = p_label
        if best_label == g_label:
            n_correct += 1
    return n_correct / len(ground_truth)


# ---------------------------------------------------------------------------
# Bootstrap CIs and McNemar's test
# ---------------------------------------------------------------------------

def bootstrap_ci(
    values: Sequence[float],
    n_resamples: int = 10_000,
    ci: float = 0.95,
    seed: int | None = None,
) -> tuple[float, float]:
    """Percentile bootstrap CI for the mean of `values`."""
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype=float)
    n = len(arr)
    if n == 0:
        return (float("nan"), float("nan"))
    means = np.empty(n_resamples)
    for b in range(n_resamples):
        idx = rng.integers(0, n, size=n)
        means[b] = arr[idx].mean()
    alpha = (1.0 - ci) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


def mcnemar_p_value(a: Sequence[int], b: Sequence[int]) -> float:
    """Exact McNemar's test over paired binary outcomes (1=correct, 0=wrong).

    Returns the two-sided p-value of the null "classifiers are equivalent."
    """
    from scipy.stats import binomtest

    a = list(a)
    b = list(b)
    if len(a) != len(b):
        raise ValueError("a and b must have equal length")

    b_then_a = sum(1 for x, y in zip(a, b) if x == 1 and y == 0)
    a_then_b = sum(1 for x, y in zip(a, b) if x == 0 and y == 1)
    n_disc = b_then_a + a_then_b
    if n_disc == 0:
        return 1.0
    result = binomtest(
        k=min(b_then_a, a_then_b), n=n_disc, p=0.5, alternative="two-sided",
    )
    return float(result.pvalue)
