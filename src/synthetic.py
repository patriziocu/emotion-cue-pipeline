"""Synthetic cue activation time-series generator.

Two generators:
- `generate_time_series`: idealized (clean Gaussian noise, flat baseline,
  one-signal-per-segment). Kept for comparison/baseline.
- `generate_realistic_timeseries`: messy, closer to production — correlated
  per-modality noise, per-cue elevated baselines, blended segments where
  two signals are simultaneously active, per-cue reliability, and
  exponential cue leakage (emotional inertia) across segment boundaries.

Also exposes per-case (single-vector) generators used by Notebook 1:
- `make_clean_case`: sample a one-signal-dominant cue vector.
- `make_ambiguous_case`: sample a vector where `primary` and `rival` share
  cues; primary's distinguishing cues are present but moderate and rival's
  distinguishing cues are absent, so the discriminator rules resolve it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.special import expit  # sigmoid

from .ontology import (
    get_cue_index,
    get_cue_modality,
    get_flat_cue_list,
    load_ontology,
)


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Segment:
    """One emotional segment in a trajectory."""
    signal: str
    start_s: float
    end_s: float
    primary_cues: dict[str, float] = field(default_factory=dict)
    secondary_cues: dict[str, float] = field(default_factory=dict)
    persistent_cues: dict[str, float] = field(default_factory=dict)
    # Names of other signals that are simultaneously co-active for some
    # portion of this segment. Purely informational (used by downstream
    # evaluation to score blended ground truth); does not affect generation.
    blend_signals: list[str] = field(default_factory=list)


@dataclass
class Scenario:
    """A full emotional trajectory with ground-truth segments."""
    name: str
    description: str
    duration_s: float
    segments: list[Segment]
    ground_truth_boundaries: list[float] = field(default_factory=list)

    def __post_init__(self):
        if not self.ground_truth_boundaries:
            self.ground_truth_boundaries = [
                seg.start_s for seg in self.segments[1:]
            ]


@dataclass
class SyntheticResult:
    """Output of the generator."""
    time_series: np.ndarray       # shape (n_steps, n_cues)
    time_axis: np.ndarray         # shape (n_steps,) — center of each window in seconds
    cue_names: list[str]
    scenario: Scenario
    ground_truth_boundaries_steps: list[int]
    noise_sigma: float
    ramp_seconds: float
    # Populated only by the realistic generator
    reliability: np.ndarray | None = None   # shape (n_cues,), in [0.5, 1.0]
    baseline: np.ndarray | None = None      # shape (n_cues,)
    clean_signal: np.ndarray | None = None  # pre-noise activation matrix


# ---------------------------------------------------------------------------
# Scenario definitions
# ---------------------------------------------------------------------------

def _hard_scenario(ontology: dict) -> Scenario:
    """Engagement → Confusion → Frustration → Anxiety → Engagement.

    This is the hard case: confusion/frustration/anxiety share many cues.
    """
    return Scenario(
        name="hard",
        description=(
            "Engagement → Confusion → Frustration → Anxiety → Engagement. "
            "Adjacent signals share many cues — tests disambiguation."
        ),
        duration_s=60.0,
        segments=[
            Segment(
                signal="engagement", start_s=0, end_s=12,
                primary_cues={
                    "gaze_fixation": 0.85, "lean_forward": 0.80,
                    "pitch_elevation": 0.70, "brow_raise": 0.75,
                    "eye_widening": 0.65, "speech_rate_increase": 0.60,
                    "open_palms": 0.55,
                },
                secondary_cues={"lip_corner_pull_up": 0.40, "head_tilt": 0.30},
            ),
            Segment(
                signal="confusion", start_s=12, end_s=22,
                primary_cues={
                    "brow_furrow": 0.80, "speech_hesitation": 0.75,
                    "head_tilt": 0.70, "speech_rate_decrease": 0.75,
                    "eye_narrowing": 0.65, "filled_pauses": 0.60,
                },
                secondary_cues={
                    "gaze_avoidance": 0.35, "lip_press": 0.30,
                    "self_touching": 0.25,
                },
            ),
            Segment(
                signal="frustration", start_s=22, end_s=38,
                primary_cues={
                    "jaw_clench": 0.80, "sighing": 0.75,
                    "volume_increase": 0.70, "self_touching": 0.70,
                    "lip_press": 0.75, "filled_pauses": 0.65,
                    "fidgeting": 0.60,
                },
                secondary_cues={
                    "pitch_elevation": 0.35, "speech_rate_increase": 0.30,
                    "shoulder_tension": 0.40,
                },
                # brow_furrow persists from confusion into frustration
                persistent_cues={"brow_furrow": 0.70},
            ),
            Segment(
                signal="anxiety", start_s=38, end_s=48,
                primary_cues={
                    "fidgeting": 0.85, "gaze_avoidance": 0.80,
                    "rapid_blinking": 0.75, "speech_rate_increase": 0.70,
                    "pitch_elevation": 0.65, "filled_pauses": 0.60,
                    "self_touching": 0.70,
                },
                secondary_cues={
                    "lip_press": 0.35, "vocal_tremor": 0.40,
                    "shoulder_tension": 0.45,
                },
                # brow_furrow still lingers at reduced intensity
                persistent_cues={"brow_furrow": 0.45},
            ),
            Segment(
                signal="engagement", start_s=48, end_s=60,
                primary_cues={
                    "gaze_fixation": 0.80, "lean_forward": 0.75,
                    "pitch_elevation": 0.65, "brow_raise": 0.70,
                    "eye_widening": 0.60, "speech_rate_increase": 0.55,
                    "open_palms": 0.50,
                },
                secondary_cues={"lip_corner_pull_up": 0.35, "head_tilt": 0.25},
            ),
        ],
    )


def _easy_scenario(ontology: dict) -> Scenario:
    """Joy → Sadness — very different cue profiles."""
    return Scenario(
        name="easy",
        description="Joy → Sadness. Very distinct cue profiles, clean transition.",
        duration_s=30.0,
        segments=[
            Segment(
                signal="joy", start_s=0, end_s=15,
                primary_cues={
                    "lip_corner_pull_up": 0.90, "eye_narrowing": 0.75,
                    "brow_raise": 0.65, "pitch_elevation": 0.70,
                    "volume_increase": 0.60, "lean_forward": 0.65,
                    "open_palms": 0.55,
                },
                secondary_cues={"head_tilt": 0.35, "speech_rate_increase": 0.40},
            ),
            Segment(
                signal="sadness", start_s=15, end_s=30,
                primary_cues={
                    "inner_brow_raise": 0.80, "lip_corner_pull_down": 0.85,
                    "gaze_avoidance": 0.75, "pitch_drop": 0.70,
                    "volume_decrease": 0.75, "speech_rate_decrease": 0.70,
                    "lean_back": 0.65,
                },
                secondary_cues={
                    "vocal_tremor": 0.40, "voice_breaking": 0.35,
                    "sighing": 0.30, "shoulder_tension": 0.25,
                },
            ),
        ],
    )


def _medium_scenario(ontology: dict) -> Scenario:
    """Engagement → Boredom → Engagement — gradual disengagement and re-engagement."""
    return Scenario(
        name="medium",
        description=(
            "Engagement → Boredom → Engagement. Gradual disengagement "
            "then re-engagement — moderate overlap."
        ),
        duration_s=45.0,
        segments=[
            Segment(
                signal="engagement", start_s=0, end_s=15,
                primary_cues={
                    "gaze_fixation": 0.80, "lean_forward": 0.75,
                    "pitch_elevation": 0.65, "brow_raise": 0.70,
                    "eye_widening": 0.60, "speech_rate_increase": 0.55,
                    "open_palms": 0.50,
                },
                secondary_cues={"lip_corner_pull_up": 0.35},
            ),
            Segment(
                signal="boredom", start_s=15, end_s=30,
                primary_cues={
                    "gaze_avoidance": 0.80, "eye_narrowing": 0.65,
                    "monotone_flattening": 0.75, "volume_decrease": 0.70,
                    "speech_rate_decrease": 0.65, "sighing": 0.60,
                    "lean_back": 0.70,
                },
                secondary_cues={"fidgeting": 0.35, "self_touching": 0.30},
            ),
            Segment(
                signal="engagement", start_s=30, end_s=45,
                primary_cues={
                    "gaze_fixation": 0.75, "lean_forward": 0.70,
                    "pitch_elevation": 0.60, "brow_raise": 0.65,
                    "eye_widening": 0.55, "speech_rate_increase": 0.50,
                    "open_palms": 0.45,
                },
                secondary_cues={"lip_corner_pull_up": 0.30},
            ),
        ],
    )


SCENARIOS = {
    "hard": _hard_scenario,
    "easy": _easy_scenario,
    "medium": _medium_scenario,
}


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

def _sigmoid_transition(
    t: np.ndarray,
    center: float,
    ramp_seconds: float,
) -> np.ndarray:
    """Smooth 0→1 transition centered at `center` over `ramp_seconds`.

    Uses the logistic sigmoid: expit((t - center) / (ramp_seconds / 6)).
    The divisor of 6 means the ramp covers ~±3 standard deviations,
    so ~95% of the transition happens within `ramp_seconds`.
    """
    scale = ramp_seconds / 6.0 if ramp_seconds > 0 else 1e-3
    return expit((t - center) / scale)


def generate_time_series(
    scenario_name: str = "hard",
    window_s: float = 2.0,
    noise_sigma: float = 0.08,
    ramp_seconds: float = 3.0,
    seed: int | None = 42,
    ontology: dict | None = None,
) -> SyntheticResult:
    """Generate a synthetic cue activation time series.

    Parameters
    ----------
    scenario_name : str
        One of "hard", "easy", "medium".
    window_s : float
        Width of each time window in seconds.
    noise_sigma : float
        Standard deviation of additive Gaussian noise.
    ramp_seconds : float
        Duration of sigmoid transition ramps between segments.
    seed : int or None
        Random seed for reproducibility.
    ontology : dict or None
        Pre-loaded ontology dict; loaded from default path if None.

    Returns
    -------
    SyntheticResult with the time series matrix, metadata, and ground truth.
    """
    if ontology is None:
        ontology = load_ontology()

    rng = np.random.default_rng(seed)

    scenario_fn = SCENARIOS[scenario_name]
    scenario = scenario_fn(ontology)

    cue_names = get_flat_cue_list(ontology)
    cue_idx = get_cue_index(ontology)
    n_cues = len(cue_names)

    n_steps = int(scenario.duration_s / window_s)
    # Time axis: center of each window
    t = np.array([(i + 0.5) * window_s for i in range(n_steps)])

    # Base activation: low background for all cues
    baseline = 0.08
    signal = np.full((n_steps, n_cues), baseline)

    segments = scenario.segments

    for seg_i, seg in enumerate(segments):
        # Merge all cue targets for this segment
        all_cues: dict[str, float] = {}
        all_cues.update(seg.persistent_cues)
        all_cues.update(seg.secondary_cues)
        all_cues.update(seg.primary_cues)  # primary overwrites if overlap

        # Build onset ramp (0→1 at segment start)
        if seg_i == 0:
            onset = np.ones_like(t)
        else:
            onset = _sigmoid_transition(t, seg.start_s, ramp_seconds)

        # Build offset ramp (1→0 at segment end)
        if seg_i == len(segments) - 1:
            offset = np.ones_like(t)
        else:
            offset = 1.0 - _sigmoid_transition(t, seg.end_s, ramp_seconds)

        # Combined envelope
        envelope = onset * offset

        for cue_name, target_val in all_cues.items():
            if cue_name not in cue_idx:
                continue
            ci = cue_idx[cue_name]
            contribution = baseline + (target_val - baseline) * envelope
            # Additive blending: take the max with existing value so
            # overlapping segments (during transitions) keep the higher activation
            signal[:, ci] = np.maximum(signal[:, ci], contribution)

    # Add Gaussian noise
    noise = rng.normal(0, noise_sigma, signal.shape)
    signal = signal + noise

    # Clip to [0, 1]
    signal = np.clip(signal, 0.0, 1.0)

    # Convert ground-truth boundaries to step indices
    gt_boundaries_steps = []
    for boundary_s in scenario.ground_truth_boundaries:
        step = int(round(boundary_s / window_s))
        step = min(step, n_steps - 1)
        gt_boundaries_steps.append(step)

    return SyntheticResult(
        time_series=signal,
        time_axis=t,
        cue_names=cue_names,
        scenario=scenario,
        ground_truth_boundaries_steps=gt_boundaries_steps,
        noise_sigma=noise_sigma,
        ramp_seconds=ramp_seconds,
    )


# ---------------------------------------------------------------------------
# Realistic generator: correlated noise, reliability, blends, leakage
# ---------------------------------------------------------------------------

# Per-cue detection reliability. Scores approximate how well a VLM can pick
# each cue out of a webcam frame: geometric/postural cues with clear visual
# extent are easier, subtle lip/chin movements and vocal tremor are noisier.
# Cues not listed default to 0.80.
CUE_RELIABILITY: dict[str, float] = {
    # High: large, geometric, well-localized
    "gaze_fixation": 0.95,
    "lean_forward": 0.92,
    "lean_back": 0.92,
    "jaw_clench": 0.88,
    "jaw_drop": 0.88,
    "open_palms": 0.90,
    "crossed_arms": 0.90,
    "volume_increase": 0.90,
    "volume_decrease": 0.88,
    # Medium: reliably visible but subject to lighting / pose
    "brow_furrow": 0.78,
    "brow_raise": 0.78,
    "inner_brow_raise": 0.72,
    "eye_narrowing": 0.75,
    "eye_widening": 0.78,
    "gaze_avoidance": 0.78,
    "lip_corner_pull_up": 0.80,
    "lip_corner_pull_down": 0.78,
    "fidgeting": 0.72,
    "head_tilt": 0.82,
    "shoulder_tension": 0.70,
    "self_touching": 0.78,
    "pitch_elevation": 0.82,
    "pitch_drop": 0.80,
    "speech_rate_increase": 0.82,
    "speech_rate_decrease": 0.80,
    "speech_hesitation": 0.72,
    "filled_pauses": 0.82,
    "sighing": 0.70,
    "rapid_blinking": 0.75,
    "monotone_flattening": 0.70,
    # Low: small, subtle, or easily confused with neighbors
    "lip_tightening": 0.58,
    "lip_press": 0.62,
    "chin_raise": 0.55,
    "nose_wrinkle": 0.65,
    "vocal_tremor": 0.55,
    "voice_breaking": 0.60,
}

# Cues whose baseline activation is elevated: real people fidget a little
# when engaged, furrow a little when thinking, touch their face when
# listening. These never sit near zero in a natural conversation.
HIGH_BASELINE_CUES: set[str] = {
    "fidgeting",
    "brow_furrow",
    "self_touching",
    "head_tilt",
    "eye_narrowing",
    "gaze_fixation",
}


def _build_reliability_vector(cue_names: Sequence[str]) -> np.ndarray:
    return np.array(
        [CUE_RELIABILITY.get(name, 0.80) for name in cue_names],
        dtype=float,
    )


def _build_baseline_vector(
    cue_names: Sequence[str],
    rng: np.random.Generator,
    low_range: tuple[float, float] = (0.10, 0.25),
    high_range: tuple[float, float] = (0.15, 0.30),
) -> np.ndarray:
    """Elevated, per-cue-varying resting activation.

    Inactive cues drift around a cue-specific baseline rather than ~0 —
    this is what makes the signal-to-noise ratio realistic.
    """
    baseline = np.empty(len(cue_names))
    for i, name in enumerate(cue_names):
        if name in HIGH_BASELINE_CUES:
            baseline[i] = rng.uniform(*high_range)
        else:
            baseline[i] = rng.uniform(*low_range)
    return baseline


def _modality_groups(ontology: dict, cue_names: Sequence[str]) -> list[list[int]]:
    """Column indices per modality — for correlated noise grouping."""
    modality_of = get_cue_modality(ontology)
    groups: dict[str, list[int]] = {"facial": [], "vocal": [], "postural": []}
    for i, name in enumerate(cue_names):
        groups[modality_of[name]].append(i)
    return [groups["facial"], groups["vocal"], groups["postural"]]


def _generate_correlated_noise(
    n_timesteps: int,
    n_cues: int,
    modality_groups: list[list[int]],
    rng: np.random.Generator,
    within_corr: float = 0.40,
    between_corr: float = 0.10,
    sigma: float = 0.10,
) -> np.ndarray:
    """Noise with global + modality-shared + per-cue components.

    Real cue-extraction errors are correlated within modality (lighting
    change degrades all facial cues together; mic glitches hit all vocal
    cues). A small global component simulates camera/codec quality.
    """
    noise = np.zeros((n_timesteps, n_cues))
    # Slight global (camera/codec) component across all cues
    global_noise = rng.standard_normal((n_timesteps, 1)) * between_corr * sigma
    noise += global_noise
    # Per-modality shared component
    for group in modality_groups:
        if not group:
            continue
        shared = rng.standard_normal((n_timesteps, 1)) * within_corr * sigma
        noise[:, group] += shared
    # Independent per-cue component, scaled so total variance is ~sigma^2
    independent_scale = np.sqrt(max(1.0 - within_corr**2 - between_corr**2, 1e-6)) * sigma
    noise += rng.standard_normal((n_timesteps, n_cues)) * independent_scale
    return noise


def _apply_cue_leakage(
    signal: np.ndarray,
    boundary_steps: list[int],
    dt: float,
    tau: float = 6.0,
    fraction: float = 0.5,
) -> np.ndarray:
    """Exponential bleed-through of previous-segment cues.

    At each boundary, the activation vector just *before* the boundary
    decays with time constant `tau` (seconds) into subsequent timesteps
    at `fraction` strength. Implemented as np.maximum, so leakage only
    lifts cues that would otherwise be lower — it never masks a stronger
    new activation.
    """
    out = signal.copy()
    n_steps = out.shape[0]
    for bidx in boundary_steps:
        if bidx <= 0 or bidx >= n_steps:
            continue
        pre = out[bidx - 1].copy() * fraction
        for t in range(bidx, n_steps):
            elapsed = (t - bidx) * dt
            decayed = pre * np.exp(-elapsed / tau)
            out[t] = np.maximum(out[t], decayed)
            # early exit once decay is negligible
            if elapsed > 5 * tau:
                break
    return out


# ---------------------------------------------------------------------------
# Realistic scenarios
# ---------------------------------------------------------------------------

def _realistic_scenario(ontology: dict) -> Scenario:
    """The 60s 'realistic' scenario described in the Phase 2 brief.

    Timeline:
        0–15s   engagement (sustained, clear)
        15–18s  surprise (brief flash, 3s)
        18–28s  confusion (offsets at 28 → 5s overlap with frustration)
        23–35s  frustration (onsets at 23 during confusion)
        35–42s  anxiety (carries residual frustration cues)
        42–60s  engagement returning (elevated baseline from prior anxiety)

    Overlapping segments produce the blended 23–28s region naturally via the
    sigmoid envelope / np.maximum blending. Residual cues in the final two
    segments are provided via persistent_cues and by the post-hoc cue-leakage
    pass in `generate_realistic_timeseries`.
    """
    return Scenario(
        name="realistic",
        description=(
            "Engagement → Surprise → blended Confusion+Frustration → "
            "Anxiety (with residual frustration) → Engagement (with residual "
            "anxiety). Mixed emotions, elevated baselines, inertia."
        ),
        duration_s=60.0,
        segments=[
            Segment(
                signal="engagement", start_s=0, end_s=15,
                primary_cues={
                    "gaze_fixation": 0.82, "lean_forward": 0.78,
                    "pitch_elevation": 0.65, "brow_raise": 0.70,
                    "eye_widening": 0.60, "speech_rate_increase": 0.55,
                    "open_palms": 0.50,
                },
                secondary_cues={"lip_corner_pull_up": 0.38, "head_tilt": 0.30},
            ),
            Segment(
                signal="surprise", start_s=15, end_s=18,
                primary_cues={
                    "eye_widening": 0.88, "brow_raise": 0.85,
                    "jaw_drop": 0.72, "pitch_elevation": 0.78,
                    "speech_hesitation": 0.65, "lean_back": 0.55,
                },
                secondary_cues={"rapid_blinking": 0.45, "open_palms": 0.35},
            ),
            Segment(
                # Confusion ends at 28 → overlaps frustration (23–35) for 5s
                signal="confusion", start_s=18, end_s=28,
                primary_cues={
                    "brow_furrow": 0.80, "speech_hesitation": 0.72,
                    "head_tilt": 0.68, "speech_rate_decrease": 0.70,
                    "eye_narrowing": 0.60, "filled_pauses": 0.62,
                },
                secondary_cues={
                    "gaze_avoidance": 0.38, "lip_press": 0.32,
                    "self_touching": 0.30,
                },
                blend_signals=["frustration"],  # 23–28s
            ),
            Segment(
                # Frustration onsets at 23, during confusion
                signal="frustration", start_s=23, end_s=35,
                primary_cues={
                    # Deliberately in the blended range per the brief
                    # (0.6-0.7 primary) so this is genuinely ambiguous
                    "jaw_clench": 0.68, "sighing": 0.62,
                    "volume_increase": 0.60, "self_touching": 0.65,
                    "lip_press": 0.62, "filled_pauses": 0.60,
                    "fidgeting": 0.58,
                },
                secondary_cues={
                    "pitch_elevation": 0.38, "speech_rate_increase": 0.32,
                    "shoulder_tension": 0.42,
                },
                # brow_furrow lingers from confusion
                persistent_cues={"brow_furrow": 0.65},
                blend_signals=["confusion"],  # 23–28s
            ),
            Segment(
                # Anxiety at 35–42, with residual frustration (bleed-through).
                # Primary cues at 0.35-0.50 are intentionally moderate so the
                # segment reads as a blend rather than a clean anxiety peak.
                signal="anxiety", start_s=35, end_s=42,
                primary_cues={
                    "fidgeting": 0.72, "gaze_avoidance": 0.70,
                    "rapid_blinking": 0.62, "speech_rate_increase": 0.55,
                    "pitch_elevation": 0.50, "filled_pauses": 0.50,
                    "self_touching": 0.60,
                },
                secondary_cues={
                    "lip_press": 0.38, "vocal_tremor": 0.42,
                    "shoulder_tension": 0.50,
                },
                # Residual frustration cues
                persistent_cues={
                    "jaw_clench": 0.40, "sighing": 0.35,
                    "brow_furrow": 0.42,
                },
                blend_signals=["frustration"],
            ),
            Segment(
                # Re-engagement, but anxiety residues don't fully reset
                signal="engagement", start_s=42, end_s=60,
                primary_cues={
                    "gaze_fixation": 0.75, "lean_forward": 0.68,
                    "pitch_elevation": 0.58, "brow_raise": 0.62,
                    "eye_widening": 0.52, "speech_rate_increase": 0.50,
                    "open_palms": 0.45,
                },
                secondary_cues={"lip_corner_pull_up": 0.32, "head_tilt": 0.28},
                # Fidgeting and shoulder tension don't fully decay
                persistent_cues={
                    "fidgeting": 0.38, "shoulder_tension": 0.32,
                    "self_touching": 0.28,
                },
                blend_signals=["anxiety"],
            ),
        ],
        # Primary-signal change points. We split the 23–35 blend at its
        # midpoint (26s) so evaluation has a defined "dominant label" flip.
        ground_truth_boundaries=[15.0, 18.0, 26.0, 35.0, 42.0],
    )


def _stress_test_scenario(ontology: dict) -> Scenario:
    """Worst-case scenario engineered to break the pipeline.

    - Very short segments (3–4s)
    - All transitions blended (adjacent segments overlap)
    - Adjacent signals (anxiety / frustration / confusion) share 50–70%
      of their cues via the ontology's overlap_map
    - Intended to be run with high noise (sigma ≈ 0.15)
    """
    return Scenario(
        name="stress_test",
        description=(
            "Rapid-fire cycling between three cue-sharing signals "
            "(confusion ↔ frustration ↔ anxiety). Short segments, heavy "
            "overlap, high noise — designed to surface pipeline failure modes."
        ),
        duration_s=24.0,
        segments=[
            Segment(
                signal="confusion", start_s=0, end_s=5,
                primary_cues={
                    "brow_furrow": 0.65, "speech_hesitation": 0.60,
                    "head_tilt": 0.55, "speech_rate_decrease": 0.58,
                    "eye_narrowing": 0.50, "filled_pauses": 0.55,
                },
                secondary_cues={"self_touching": 0.35, "lip_press": 0.30},
                blend_signals=["frustration"],
            ),
            Segment(
                signal="frustration", start_s=3, end_s=9,
                primary_cues={
                    "brow_furrow": 0.62, "lip_press": 0.55,
                    "jaw_clench": 0.48, "sighing": 0.50,
                    "filled_pauses": 0.52, "self_touching": 0.55,
                    "fidgeting": 0.50,
                },
                secondary_cues={"shoulder_tension": 0.40},
                blend_signals=["confusion", "anxiety"],
            ),
            Segment(
                signal="anxiety", start_s=7, end_s=13,
                primary_cues={
                    "brow_furrow": 0.58, "fidgeting": 0.62,
                    "self_touching": 0.55, "filled_pauses": 0.55,
                    "rapid_blinking": 0.50, "gaze_avoidance": 0.55,
                    "pitch_elevation": 0.45,
                },
                secondary_cues={"lip_press": 0.38, "shoulder_tension": 0.45},
                blend_signals=["frustration"],
            ),
            Segment(
                signal="confusion", start_s=11, end_s=17,
                primary_cues={
                    "brow_furrow": 0.60, "head_tilt": 0.55,
                    "speech_hesitation": 0.55, "eye_narrowing": 0.50,
                    "filled_pauses": 0.55, "speech_rate_decrease": 0.58,
                },
                secondary_cues={"gaze_avoidance": 0.40, "self_touching": 0.35},
                blend_signals=["anxiety", "frustration"],
            ),
            Segment(
                signal="frustration", start_s=15, end_s=21,
                primary_cues={
                    "jaw_clench": 0.55, "sighing": 0.52,
                    "lip_press": 0.55, "self_touching": 0.55,
                    "fidgeting": 0.52, "brow_furrow": 0.60,
                    "filled_pauses": 0.50,
                },
                secondary_cues={"volume_increase": 0.40, "shoulder_tension": 0.38},
                blend_signals=["confusion"],
            ),
            Segment(
                signal="anxiety", start_s=19, end_s=24,
                primary_cues={
                    "fidgeting": 0.58, "gaze_avoidance": 0.55,
                    "rapid_blinking": 0.52, "filled_pauses": 0.55,
                    "self_touching": 0.55, "pitch_elevation": 0.48,
                    "brow_furrow": 0.55,
                },
                secondary_cues={"vocal_tremor": 0.40, "shoulder_tension": 0.45},
                blend_signals=["frustration"],
            ),
        ],
        # Dominant-label boundaries at the midpoint of each overlap region
        ground_truth_boundaries=[4.0, 8.0, 12.0, 16.0, 20.0],
    )


REALISTIC_SCENARIOS = {
    "realistic": _realistic_scenario,
    "stress_test": _stress_test_scenario,
}


# ---------------------------------------------------------------------------
# Realistic generator
# ---------------------------------------------------------------------------

def generate_realistic_timeseries(
    scenario_name: str = "realistic",
    window_s: float = 2.0,
    noise_sigma: float = 0.10,
    ramp_seconds: float = 3.0,
    within_modality_corr: float = 0.40,
    between_modality_corr: float = 0.10,
    reliability_noise_boost: float = 0.6,
    leakage_tau_s: float = 6.0,
    leakage_fraction: float = 0.45,
    seed: int | None = 42,
    ontology: dict | None = None,
) -> SyntheticResult:
    """Messy, production-flavored cue time series.

    Differences from `generate_time_series`:
      * Correlated noise within each modality (facial / vocal / postural)
        plus a small global component.
      * Per-cue elevated resting baselines (0.10–0.25, higher for
        chronically-active cues like fidgeting / brow_furrow).
      * Per-cue detection reliability scales the target activation down
        and the noise up — low-reliability cues carry more uncertainty.
      * Exponential cue leakage at each segment boundary (emotional inertia).
      * Scenarios include explicit co-active (blended) segments.

    Parameters
    ----------
    scenario_name : str
        "realistic" (60s, 5 boundaries, 1 blend) or
        "stress_test" (24s, 5 boundaries, every transition blended).
    noise_sigma : float
        Base noise scale *before* per-cue reliability boost.
    reliability_noise_boost : float
        Extra noise multiplier for unreliable cues — a cue with reliability
        r gets noise scaled by ``1 + boost * (1 - r)``. At boost=0.6, a
        reliability-0.55 cue receives ~1.27× the base noise.
    leakage_tau_s, leakage_fraction : float
        Time constant (s) and peak intensity of exponential bleed-through
        of prior-segment cue values into the next segment.
    """
    if ontology is None:
        ontology = load_ontology()

    rng = np.random.default_rng(seed)

    if scenario_name in REALISTIC_SCENARIOS:
        scenario = REALISTIC_SCENARIOS[scenario_name](ontology)
    elif scenario_name in SCENARIOS:
        # Allow using the realistic machinery on the old scenarios too
        scenario = SCENARIOS[scenario_name](ontology)
    else:
        raise ValueError(
            f"Unknown scenario {scenario_name!r}. "
            f"Options: {list(REALISTIC_SCENARIOS) + list(SCENARIOS)}"
        )

    cue_names = get_flat_cue_list(ontology)
    cue_idx = get_cue_index(ontology)
    n_cues = len(cue_names)

    n_steps = int(scenario.duration_s / window_s)
    t = np.array([(i + 0.5) * window_s for i in range(n_steps)])

    # ---- Per-cue baseline (elevated, per-cue varying) -------------------
    baseline = _build_baseline_vector(cue_names, rng)
    signal = np.broadcast_to(baseline, (n_steps, n_cues)).astype(float).copy()

    # ---- Reliability vector --------------------------------------------
    reliability = _build_reliability_vector(cue_names)

    # ---- Build activation envelopes per segment -------------------------
    # Use overlapping sigmoids + np.maximum, same as the clean generator,
    # so segments that overlap in the scenario definition produce blended
    # regions naturally. Target values are multiplied by reliability so
    # unreliable cues never hit their full nominal activation.
    segments = scenario.segments
    for seg in segments:
        all_cues: dict[str, float] = {}
        all_cues.update(seg.persistent_cues)
        all_cues.update(seg.secondary_cues)
        all_cues.update(seg.primary_cues)

        # Segments now have explicit start/end in the scenario; we build
        # both ramps from those, so overlapping segments produce blends.
        onset = _sigmoid_transition(t, seg.start_s, ramp_seconds)
        offset = 1.0 - _sigmoid_transition(t, seg.end_s, ramp_seconds)
        # If the segment starts at t=0 the onset sigmoid is effectively 1
        # from the first sample (center 0.5 ≫ t=0 minus ramp_seconds).
        envelope = onset * offset

        for cue_name, target_val in all_cues.items():
            if cue_name not in cue_idx:
                continue
            ci = cue_idx[cue_name]
            effective_target = target_val * reliability[ci]
            contribution = baseline[ci] + (effective_target - baseline[ci]) * envelope
            signal[:, ci] = np.maximum(signal[:, ci], contribution)

    clean_signal = signal.copy()

    # ---- Cue leakage (exponential bleed across boundaries) --------------
    boundary_steps = [
        int(round(b / window_s)) for b in scenario.ground_truth_boundaries
    ]
    signal = _apply_cue_leakage(
        signal,
        boundary_steps=boundary_steps,
        dt=window_s,
        tau=leakage_tau_s,
        fraction=leakage_fraction,
    )

    # ---- Correlated noise with per-cue reliability scaling --------------
    mod_groups = _modality_groups(ontology, cue_names)
    base_noise = _generate_correlated_noise(
        n_timesteps=n_steps,
        n_cues=n_cues,
        modality_groups=mod_groups,
        rng=rng,
        within_corr=within_modality_corr,
        between_corr=between_modality_corr,
        sigma=noise_sigma,
    )
    # Scale noise up for low-reliability cues
    per_cue_noise_scale = 1.0 + reliability_noise_boost * (1.0 - reliability)
    signal = signal + base_noise * per_cue_noise_scale[None, :]

    # ---- Final clamp ----------------------------------------------------
    signal = np.clip(signal, 0.0, 1.0)

    gt_boundaries_steps: list[int] = []
    for boundary_s in scenario.ground_truth_boundaries:
        step = int(round(boundary_s / window_s))
        step = max(0, min(step, n_steps - 1))
        gt_boundaries_steps.append(step)

    return SyntheticResult(
        time_series=signal,
        time_axis=t,
        cue_names=cue_names,
        scenario=scenario,
        ground_truth_boundaries_steps=gt_boundaries_steps,
        noise_sigma=noise_sigma,
        ramp_seconds=ramp_seconds,
        reliability=reliability,
        baseline=baseline,
        clean_signal=clean_signal,
    )


# ---------------------------------------------------------------------------
# Per-case (single-vector) generators for Notebook 1
# ---------------------------------------------------------------------------

def _empty_vector(cue_names: Sequence[str]) -> dict[str, float]:
    return {c: 0.0 for c in cue_names}


def _uniform(rng: np.random.Generator, lo: float, hi: float) -> float:
    return round(float(rng.uniform(lo, hi)), 2)


def make_clean_case(
    signal: str,
    *,
    seed: int,
    ontology: dict | None = None,
    primary_range: tuple[float, float] = (0.70, 0.90),
    secondary_range: tuple[float, float] = (0.30, 0.50),
    noise_cue_count: int = 2,
    noise_range: tuple[float, float] = (0.05, 0.18),
) -> dict[str, float]:
    """Sample a 'clean' cue vector dominated by `signal`'s primary cues.

    Other signals' primary cues are left at 0.0 except for a small number
    of randomly chosen background cues at low noise level — producing a
    vector with one dominant signal and no competing evidence.
    """
    if ontology is None:
        ontology = load_ontology()
    cue_names = get_flat_cue_list(ontology)
    rng = np.random.default_rng(seed)

    vec = _empty_vector(cue_names)
    sig_data = ontology["signals"][signal]

    for cue in sig_data["primary_cues"]:
        vec[cue] = _uniform(rng, *primary_range)
    for cue in sig_data.get("secondary_cues", []):
        vec[cue] = _uniform(rng, *secondary_range)

    # Scatter a few low-level noise cues on unrelated cues
    used = set(sig_data["primary_cues"]) | set(sig_data.get("secondary_cues", []))
    candidates = [c for c in cue_names if c not in used]
    picks = rng.choice(len(candidates), size=min(noise_cue_count, len(candidates)),
                       replace=False)
    for idx in picks:
        vec[candidates[int(idx)]] = _uniform(rng, *noise_range)

    return vec


def make_ambiguous_case(
    primary: str,
    rival: str,
    *,
    seed: int,
    ontology: dict | None = None,
    shared_range: tuple[float, float] = (0.60, 0.80),
    primary_distinct_range: tuple[float, float] = (0.40, 0.60),
    rival_distinct_range: tuple[float, float] = (0.00, 0.15),
    secondary_range: tuple[float, float] = (0.25, 0.45),
    noise_cue_count: int = 2,
    noise_range: tuple[float, float] = (0.05, 0.20),
) -> dict[str, float]:
    """Sample a vector where `primary` and `rival` share salient cues.

    Shared cues sit in the high range (misleading on their own). Primary's
    unique primary cues are moderate (present but not overwhelming).
    Rival's unique primary cues are near zero (the discriminator signal).
    Solving this case requires the ontology's pairwise discriminator rules.
    """
    if ontology is None:
        ontology = load_ontology()
    cue_names = get_flat_cue_list(ontology)
    rng = np.random.default_rng(seed)

    prim_primary = set(ontology["signals"][primary]["primary_cues"])
    prim_secondary = set(ontology["signals"][primary].get("secondary_cues", []))
    riv_primary = set(ontology["signals"][rival]["primary_cues"])

    shared = prim_primary & riv_primary
    primary_only = prim_primary - riv_primary
    rival_only = riv_primary - prim_primary

    vec = _empty_vector(cue_names)
    for cue in shared:
        vec[cue] = _uniform(rng, *shared_range)
    for cue in primary_only:
        vec[cue] = _uniform(rng, *primary_distinct_range)
    for cue in rival_only:
        vec[cue] = _uniform(rng, *rival_distinct_range)
    for cue in prim_secondary - riv_primary:
        # Primary's secondary cues reinforce the correct answer at moderate levels
        vec[cue] = max(vec[cue], _uniform(rng, *secondary_range))

    # Background noise on unrelated cues
    touched = prim_primary | prim_secondary | riv_primary
    candidates = [c for c in cue_names if c not in touched]
    picks = rng.choice(len(candidates), size=min(noise_cue_count, len(candidates)),
                       replace=False)
    for idx in picks:
        vec[candidates[int(idx)]] = _uniform(rng, *noise_range)

    return vec
