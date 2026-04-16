"""Ablation harness: 3 (boundary) × 3 (classification) grid on the scenario bank."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .cascade import classify_cascade, classify_flat
from .metrics import boundary_f1, segment_accuracy
from .ontology import build_signal_profile
from .rescue import rescue_close_call
from .scenarios import ScenarioRun
from .segmentation import (
    DEFAULT_PENALTY_SWEEP,
    auto_select_penalty,
    detect_change_points,
)


BOUNDARY_METHODS = ("fixed_window", "pelt_l2", "pelt_rbf")
CLASSIFICATION_METHODS = ("flat", "cascade_no_rescue", "cascade_rescue")


@dataclass
class AblationConfig:
    boundary_methods: list[str] = field(default_factory=lambda: list(BOUNDARY_METHODS))
    classification_methods: list[str] = field(default_factory=lambda: list(CLASSIFICATION_METHODS))
    tolerance_s: float = 2.0
    fixed_window_s: float = 5.0
    close_call_delta: float = 0.05


@dataclass
class AblationResult:
    per_cell: dict[tuple[str, str], list[dict[str, Any]]]


# ---------------------------------------------------------------------------
# Boundary method dispatch
# ---------------------------------------------------------------------------

def _detect_boundaries(
    method: str, signal: np.ndarray, time_axis: np.ndarray, window_s: float,
) -> tuple[list[float], dict]:
    """Return (change_point_seconds, metadata)."""
    if method == "fixed_window":
        duration_s = float(time_axis[-1] + (time_axis[1] - time_axis[0]))
        boundaries = [
            k * window_s for k in range(1, int(np.ceil(duration_s / window_s)))
            if k * window_s < duration_s
        ]
        return boundaries, {"selected_penalty": None}

    if method in ("pelt_l2", "pelt_rbf"):
        model = "l2" if method == "pelt_l2" else "rbf"
        penalty, meta = auto_select_penalty(signal, model=model)
        det = detect_change_points(
            signal, time_axis, algorithm="pelt", model=model, penalty=penalty,
        )
        return list(det.change_points_seconds), {"selected_penalty": penalty, **meta}

    raise ValueError(f"Unknown boundary method: {method}")


# ---------------------------------------------------------------------------
# Classification dispatch
# ---------------------------------------------------------------------------

def _boundaries_to_segments(
    boundaries_s: list[float], duration_s: float,
) -> list[tuple[float, float]]:
    """Convert a list of internal boundary times into [start, end] segment intervals."""
    edges = [0.0] + sorted(boundaries_s) + [duration_s]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _segment_mean_activation(
    signal: np.ndarray, time_axis: np.ndarray, start_s: float, end_s: float,
) -> np.ndarray:
    window_s = time_axis[1] - time_axis[0]
    start_i = max(0, int(start_s / window_s))
    end_i = min(signal.shape[0], int(np.ceil(end_s / window_s)))
    if end_i <= start_i:
        return np.zeros(signal.shape[1])
    return signal[start_i:end_i].mean(axis=0)


def _classify_segments(
    method: str,
    segments: list[tuple[float, float]],
    signal: np.ndarray,
    time_axis: np.ndarray,
    ontology: dict,
    close_call_delta: float,
    llm_client,
) -> tuple[list[tuple[float, float, str]], int, int]:
    """Return (labeled_segments, rescue_fires, rescue_flips)."""
    labeled: list[tuple[float, float, str]] = []
    fires = 0
    flips = 0

    for start_s, end_s in segments:
        vec = _segment_mean_activation(signal, time_axis, start_s, end_s)
        if method == "flat":
            res = classify_flat(vec, ontology)
            labeled.append((start_s, end_s, res.predicted_signal))
        elif method == "cascade_no_rescue":
            res = classify_cascade(vec, ontology, close_call_delta=close_call_delta)
            labeled.append((start_s, end_s, res.predicted_signal))
        elif method == "cascade_rescue":
            cascade = classify_cascade(vec, ontology, close_call_delta=close_call_delta)
            if cascade.close_call:
                r = rescue_close_call(
                    cue_vector=vec, cascade=cascade, ontology=ontology, client=llm_client,
                )
                fires += 1
                if r.flipped:
                    flips += 1
                labeled.append((start_s, end_s, r.final_signal))
            else:
                labeled.append((start_s, end_s, cascade.predicted_signal))
        else:
            raise ValueError(f"Unknown classification method: {method}")
    return labeled, fires, flips


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run_ablation(
    bank: list[ScenarioRun],
    ontology: dict,
    config: AblationConfig,
    llm_client=None,
) -> AblationResult:
    """Run the full 3×3 ablation and return per-cell metric rows."""
    per_cell: dict[tuple[str, str], list[dict[str, Any]]] = {
        (b, c): [] for b in config.boundary_methods for c in config.classification_methods
    }

    for run in bank:
        signal = run.time_series
        time_axis = run.time_axis
        assert signal is not None, f"run {run.template_id}:{run.seed} not materialized"
        duration_s = float(run.scenario.duration_s)

        gt_boundaries_s = run.ground_truth_boundaries_s
        gt_segments = [
            (seg.start_s, seg.end_s, seg.signal) for seg in run.scenario.segments
        ]

        for b_method in config.boundary_methods:
            pred_boundaries_s, b_meta = _detect_boundaries(
                b_method, signal, time_axis, config.fixed_window_s,
            )
            segs = _boundaries_to_segments(pred_boundaries_s, duration_s)

            f1, f1_meta = boundary_f1(
                pred_boundaries_s, gt_boundaries_s, tolerance_s=config.tolerance_s,
            )
            mae_terms = []
            for g in gt_boundaries_s:
                if pred_boundaries_s:
                    mae_terms.append(min(abs(g - p) for p in pred_boundaries_s))
                else:
                    mae_terms.append(config.tolerance_s)
            mae = float(np.mean(mae_terms)) if mae_terms else 0.0

            for c_method in config.classification_methods:
                labeled, fires, flips = _classify_segments(
                    c_method, segs, signal, time_axis, ontology,
                    config.close_call_delta, llm_client,
                )
                acc = segment_accuracy(labeled, gt_segments)
                per_cell[(b_method, c_method)].append({
                    "template_id": run.template_id,
                    "seed": run.seed,
                    "adjacency_type": run.template.adjacency_type,
                    "noise_profile": run.template.noise_profile,
                    "transition_style": run.template.transition_style,
                    "boundary_f1": f1,
                    "mean_boundary_error_s": mae,
                    "segment_accuracy": acc,
                    "rescue_fires": fires,
                    "rescue_flips": flips,
                    "selected_penalty": b_meta.get("selected_penalty"),
                })

    return AblationResult(per_cell=per_cell)
