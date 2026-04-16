"""Change-point detection and segment classification.

Wraps the `ruptures` library for PELT and Binseg detection,
plus ontology-based segment classification via cosine similarity.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import ruptures as rpt

from .ontology import build_signal_profile, classify_segment


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class DetectionResult:
    """Output of a change-point detection run."""
    algorithm: str
    model: str
    penalty: float
    change_points_steps: list[int]   # step indices (0-based)
    change_points_seconds: list[float]
    n_segments: int


@dataclass
class ClassifiedSegment:
    """A detected segment with its classification."""
    start_step: int
    end_step: int
    start_s: float
    end_s: float
    predicted_signal: str
    confidence: float
    top_k: list[tuple[str, float]]
    mean_activation: np.ndarray


@dataclass
class SegmentationResult:
    """Full pipeline output: detection + classification."""
    detection: DetectionResult
    segments: list[ClassifiedSegment]
    boundary_errors: list[float]  # distance to nearest GT boundary per detected CP
    mean_boundary_error: float


# ---------------------------------------------------------------------------
# Change-point detection
# ---------------------------------------------------------------------------

def detect_change_points(
    signal: np.ndarray,
    time_axis: np.ndarray,
    algorithm: str = "pelt",
    model: str = "l2",
    penalty: float = 5.0,
    n_bkps: int | None = None,
    min_size: int = 2,
    jump: int | None = None,
) -> DetectionResult:
    """Run change-point detection on a multivariate signal.

    Parameters
    ----------
    signal : np.ndarray
        Shape (n_steps, n_features).
    time_axis : np.ndarray
        Time in seconds for each step.
    algorithm : str
        "pelt" or "binseg".
    model : str
        Cost model — "l2", "rbf", "linear", etc.
    penalty : float
        Penalty parameter (controls over/under-segmentation).
    n_bkps : int or None
        Fixed number of breakpoints (Binseg only, bypasses penalty).
    min_size : int
        Minimum segment size in steps.

    Returns
    -------
    DetectionResult
    """
    pelt_kwargs: dict = {"model": model, "min_size": min_size}
    if jump is not None:
        pelt_kwargs["jump"] = jump

    if algorithm == "pelt":
        algo = rpt.Pelt(**pelt_kwargs).fit(signal)
        bkps = algo.predict(pen=penalty)
    elif algorithm == "binseg":
        algo = rpt.Binseg(**pelt_kwargs).fit(signal)
        if n_bkps is not None:
            bkps = algo.predict(n_bkps=n_bkps)
        else:
            bkps = algo.predict(pen=penalty)
    else:
        raise ValueError(f"Unknown algorithm: {algorithm}")

    # ruptures appends n_steps as the final breakpoint — remove it
    change_steps = [b for b in bkps if b < len(time_axis)]

    window_s = time_axis[1] - time_axis[0] if len(time_axis) > 1 else 2.0
    change_seconds = [step * window_s for step in change_steps]

    return DetectionResult(
        algorithm=algorithm,
        model=model,
        penalty=penalty,
        change_points_steps=change_steps,
        change_points_seconds=change_seconds,
        n_segments=len(change_steps) + 1,
    )


# ---------------------------------------------------------------------------
# Segment classification
# ---------------------------------------------------------------------------

def classify_segments(
    signal: np.ndarray,
    time_axis: np.ndarray,
    detection: DetectionResult,
    ontology: dict,
    top_k: int = 3,
) -> list[ClassifiedSegment]:
    """Classify each detected segment using cosine similarity to signal profiles."""
    profiles = build_signal_profile(ontology)

    # Build segment boundaries: [0, cp1, cp2, ..., n_steps]
    boundaries = [0] + detection.change_points_steps + [len(time_axis)]

    segments = []
    window_s = time_axis[1] - time_axis[0] if len(time_axis) > 1 else 2.0

    for i in range(len(boundaries) - 1):
        start = boundaries[i]
        end = boundaries[i + 1]
        mean_act = signal[start:end].mean(axis=0)
        top = classify_segment(mean_act, profiles, top_k=top_k)

        segments.append(ClassifiedSegment(
            start_step=start,
            end_step=end,
            start_s=start * window_s,
            end_s=end * window_s,
            predicted_signal=top[0][0],
            confidence=top[0][1],
            top_k=top,
            mean_activation=mean_act,
        ))

    return segments


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_boundaries(
    detected_steps: list[int],
    ground_truth_steps: list[int],
    window_s: float = 2.0,
) -> tuple[list[float], float]:
    """Compute per-detected-CP distance to nearest ground-truth boundary.

    Returns (list of errors in seconds, mean error in seconds).
    """
    if not detected_steps or not ground_truth_steps:
        return [], float("inf")

    gt = np.array(ground_truth_steps)
    errors = []
    for d in detected_steps:
        dist = float(np.min(np.abs(gt - d)) * window_s)
        errors.append(dist)

    return errors, float(np.mean(errors))


def boundary_detail_table(
    detected_seconds: list[float],
    ground_truth_seconds: list[float],
) -> pd.DataFrame:
    """Build a per-boundary comparison table: GT vs detected with errors.

    For each detected boundary, finds the nearest GT boundary and computes
    the signed error.  Returns a DataFrame suitable for display.
    """
    if not detected_seconds:
        return pd.DataFrame(columns=["Boundary #", "GT (s)", "Detected (s)", "Error (s)"])

    gt = np.array(ground_truth_seconds)
    rows = []
    for i, det_s in enumerate(detected_seconds):
        nearest_idx = int(np.argmin(np.abs(gt - det_s)))
        gt_s = gt[nearest_idx]
        error = det_s - gt_s
        rows.append({
            "Boundary #": i + 1,
            "GT (s)": gt_s,
            "Detected (s)": det_s,
            "Error (s)": error,
            "|Error| (s)": abs(error),
        })

    df = pd.DataFrame(rows)
    # Append summary row
    summary = pd.DataFrame([{
        "Boundary #": "Mean",
        "GT (s)": "",
        "Detected (s)": "",
        "Error (s)": "",
        "|Error| (s)": df["|Error| (s)"].mean(),
    }])
    return pd.concat([df, summary], ignore_index=True)


# ---------------------------------------------------------------------------
# Pipeline helpers
# ---------------------------------------------------------------------------

def run_full_pipeline(
    signal: np.ndarray,
    time_axis: np.ndarray,
    ground_truth_steps: list[int],
    ontology: dict,
    algorithm: str = "pelt",
    model: str = "l2",
    penalty: float = 5.0,
    jump: int | None = None,
    min_size: int = 2,
) -> SegmentationResult:
    """Run detection + classification + evaluation in one call."""
    detection = detect_change_points(
        signal, time_axis, algorithm=algorithm, model=model, penalty=penalty,
        jump=jump, min_size=min_size,
    )
    segments = classify_segments(signal, time_axis, detection, ontology)
    window_s = time_axis[1] - time_axis[0] if len(time_axis) > 1 else 2.0
    errors, mean_err = evaluate_boundaries(
        detection.change_points_steps, ground_truth_steps, window_s
    )

    return SegmentationResult(
        detection=detection,
        segments=segments,
        boundary_errors=errors,
        mean_boundary_error=mean_err,
    )


def penalty_sweep(
    signal: np.ndarray,
    time_axis: np.ndarray,
    ground_truth_steps: list[int],
    ontology: dict,
    penalties: list[float] | None = None,
    algorithm: str = "pelt",
    model: str = "l2",
    jump: int | None = None,
    min_size: int = 2,
) -> list[SegmentationResult]:
    """Run the pipeline across a range of penalty values."""
    if penalties is None:
        penalties = [1, 2, 5, 10, 15, 20, 30, 50]

    results = []
    for pen in penalties:
        result = run_full_pipeline(
            signal, time_axis, ground_truth_steps, ontology,
            algorithm=algorithm, model=model, penalty=pen,
            jump=jump, min_size=min_size,
        )
        results.append(result)

    return results


# ---------------------------------------------------------------------------
# Auto-penalty selection (kneedle elbow on n-segments vs penalty)
# ---------------------------------------------------------------------------

DEFAULT_PENALTY_SWEEP = [1.0, 2.0, 5.0, 10.0, 20.0, 50.0]
FALLBACK_PENALTY = 5.0


def auto_select_penalty(
    signal: np.ndarray,
    model: str = "l2",
    penalties: list[float] | None = None,
    min_size: int = 2,
    jump: int | None = None,
) -> tuple[float, dict]:
    """Sweep PELT penalties and pick the elbow via kneedle.

    Returns (selected_penalty, metadata).  Metadata includes the sweep
    results and whether the fallback was used.
    """
    from kneed import KneeLocator  # local import: optional dep

    penalties = penalties or list(DEFAULT_PENALTY_SWEEP)
    n_segs: list[int] = []
    for pen in penalties:
        det = detect_change_points(
            signal, time_axis=np.arange(signal.shape[0]),
            algorithm="pelt", model=model, penalty=pen,
            min_size=min_size, jump=jump,
        )
        n_segs.append(det.n_segments)

    meta = {
        "penalties_tried": penalties,
        "n_segments_per_penalty": n_segs,
        "fallback_used": False,
    }

    # If n_segments is constant across the sweep, no elbow exists -> fallback
    if len(set(n_segs)) == 1:
        meta["fallback_used"] = True
        meta["selected_penalty"] = FALLBACK_PENALTY
        return FALLBACK_PENALTY, meta

    # Kneedle on the (penalty, n_segments) curve.
    # The curve is monotonically non-increasing; kneedle expects a
    # decreasing convex curve for the "knee" interpretation.
    try:
        kl = KneeLocator(
            x=penalties, y=n_segs,
            curve="convex", direction="decreasing",
        )
        knee = kl.knee
    except Exception:
        knee = None

    if knee is None:
        meta["fallback_used"] = True
        meta["selected_penalty"] = FALLBACK_PENALTY
        return FALLBACK_PENALTY, meta

    meta["selected_penalty"] = float(knee)
    return float(knee), meta


def detect_change_points_autopen(
    signal: np.ndarray,
    time_axis: np.ndarray,
    model: str = "l2",
    min_size: int = 2,
    jump: int | None = None,
) -> tuple[DetectionResult, dict]:
    """Convenience wrapper: auto-select penalty, then run PELT."""
    penalty, meta = auto_select_penalty(
        signal, model=model, min_size=min_size, jump=jump,
    )
    det = detect_change_points(
        signal, time_axis, algorithm="pelt", model=model, penalty=penalty,
        min_size=min_size, jump=jump,
    )
    return det, meta
