"""Scenario bank generator for the Notebook 2 ablation.

Produces K templates × M seeds = K*M independent runs, stratified by
adjacency type, noise profile, and transition style.

A template encodes the structural choices (signal sequence, per-segment
durations, transition style, noise profile, adjacency stratum).
A seed then controls the stochastic realization of that template.

Time-series synthesis is done inline here (not via synthetic.generate_*)
because the existing generators only support hardcoded scenario names.
The noise model is intentionally simpler than synthetic.py's realistic
generator — it uses Beta-distributed per-cue reliability plus additive
Gaussian noise — sufficient for the ablation.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

from .ontology import (
    get_arousal_valence_tags,
    get_cue_index,
    get_flat_cue_list,
    load_ontology,
)
from .synthetic import Scenario, Segment, _sigmoid_transition


SIGNAL_ORDER: list[str] = [
    "anxiety", "fear", "anger", "sadness", "surprise", "disgust",
    "contempt", "frustration", "confusion", "engagement", "joy", "boredom",
]

# Minimal primary-cue profiles — used when building segments for a template.
# Maps signal -> dict of cue name -> activation level. Mirrors the hand-built
# profiles in src/synthetic.py `_hard_scenario` etc., but reduced to top cues.
TEMPLATE_PRIMARY_CUES: dict[str, dict[str, float]] = {
    "engagement":  {"gaze_fixation": 0.85, "lean_forward": 0.80, "brow_raise": 0.75, "pitch_elevation": 0.70, "eye_widening": 0.65},
    "confusion":   {"brow_furrow": 0.80, "speech_hesitation": 0.75, "head_tilt": 0.70, "speech_rate_decrease": 0.75, "eye_narrowing": 0.65},
    "frustration": {"jaw_clench": 0.80, "sighing": 0.75, "volume_increase": 0.70, "self_touching": 0.70, "lip_press": 0.75},
    "anxiety":     {"fidgeting": 0.85, "gaze_avoidance": 0.80, "rapid_blinking": 0.75, "speech_rate_increase": 0.70, "vocal_tremor": 0.60},
    "fear":        {"eye_widening": 0.85, "rapid_blinking": 0.75, "vocal_tremor": 0.70, "lean_back": 0.70, "brow_raise": 0.60},
    "anger":       {"jaw_clench": 0.85, "volume_increase": 0.80, "brow_furrow": 0.75, "lip_press": 0.70, "pitch_elevation": 0.65},
    "sadness":     {"gaze_downcast": 0.85, "lip_corner_pull_down": 0.80, "speech_rate_decrease": 0.75, "sighing": 0.60, "voice_breaking": 0.55},
    "surprise":    {"eye_widening": 0.90, "brow_raise": 0.85, "jaw_drop": 0.75, "pitch_elevation": 0.70, "gasping": 0.60},
    "disgust":     {"nose_wrinkle": 0.85, "upper_lip_raise": 0.80, "lean_back": 0.65, "brow_furrow": 0.55, "lip_press": 0.50},
    "contempt":    {"unilateral_lip_raise": 0.85, "eye_roll": 0.75, "head_tilt_back": 0.65, "gaze_avoidance": 0.50, "volume_decrease": 0.45},
    "joy":         {"lip_corner_pull_up": 0.90, "eye_narrowing": 0.75, "brow_raise": 0.65, "pitch_elevation": 0.70, "open_palms": 0.55},
    "boredom":     {"gaze_avoidance": 0.80, "sighing": 0.70, "speech_rate_decrease": 0.75, "head_tilt": 0.55, "volume_decrease": 0.65},
}


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ScenarioTemplate:
    """Structural choices for one scenario (deterministic given template_id)."""
    template_id: int
    signal_sequence: tuple[str, ...]
    segment_durations_s: tuple[float, ...]
    transition_style: str       # "sharp" | "ramped"
    noise_profile: str          # "beta_2_2" | "beta_5_2"
    adjacency_type: str         # "adjacent" | "distant" | "mixed"


@dataclass
class ScenarioRun:
    """One concrete run: a template + a seed + materialized scenario + data."""
    template_id: int
    seed: int
    template: ScenarioTemplate
    scenario: Scenario
    # Populated lazily when generate_bank_run is called
    time_series: np.ndarray | None = None
    time_axis: np.ndarray | None = None
    ground_truth_boundaries_s: list[float] = field(default_factory=list)
    ground_truth_boundaries_steps: list[int] = field(default_factory=list)
    ground_truth_labels: list[str] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Template sampling
# ---------------------------------------------------------------------------

def _circumplex_distance(ontology: dict, a: str, b: str) -> int:
    """Quadrant-level distance between two signals (0, 1, or 2)."""
    tags = get_arousal_valence_tags(ontology)
    da = tags[a]; db = tags[b]
    return (da["arousal"] != db["arousal"]) + (da["valence"] != db["valence"])


def _adjacency_for_sequence(ontology: dict, seq: Sequence[str]) -> str:
    """Classify a sequence as adjacent / distant / mixed based on neighbor distances."""
    if len(seq) < 2:
        return "mixed"
    dists = [_circumplex_distance(ontology, seq[i], seq[i + 1]) for i in range(len(seq) - 1)]
    mean = sum(dists) / len(dists)
    if mean <= 0.5:
        return "adjacent"
    if mean >= 1.5:
        return "distant"
    return "mixed"


def _sample_sequence_for_adjacency(
    rng: np.random.Generator, ontology: dict, target: str,
) -> list[str]:
    """Reject-sample a signal sequence until its adjacency type matches target."""
    seq: list[str] = []
    for _ in range(200):
        length = int(rng.integers(4, 6))  # 4 or 5
        seq = list(rng.choice(SIGNAL_ORDER, size=length, replace=False))
        if _adjacency_for_sequence(ontology, seq) == target:
            return seq
    # Fallback: return last sequence even if adjacency doesn't match
    return seq


def sample_scenario_template(template_id: int, ontology: dict) -> ScenarioTemplate:
    """Deterministically sample a template given its ID.

    Templates are stratified by adjacency type: template_id % 3 == 0 -> adjacent,
    1 -> distant, 2 -> mixed. This guarantees balanced strata when n_templates
    is a multiple of 3.
    """
    rng = np.random.default_rng(10_000 + template_id)
    adj_types = ["adjacent", "distant", "mixed"]
    target_adj = adj_types[template_id % 3]
    seq = _sample_sequence_for_adjacency(rng, ontology, target_adj)
    durations = tuple(float(rng.uniform(5.0, 20.0)) for _ in seq)
    transition = "ramped" if rng.random() < 0.5 else "sharp"
    noise = "beta_2_2" if rng.random() < 0.5 else "beta_5_2"
    return ScenarioTemplate(
        template_id=template_id,
        signal_sequence=tuple(seq),
        segment_durations_s=durations,
        transition_style=transition,
        noise_profile=noise,
        adjacency_type=target_adj,
    )


# ---------------------------------------------------------------------------
# Scenario materialization
# ---------------------------------------------------------------------------

def _build_scenario_from_template(t: ScenarioTemplate) -> Scenario:
    """Convert a template into a Scenario (list of Segments with cues)."""
    segments: list[Segment] = []
    t_start = 0.0
    for sig, dur in zip(t.signal_sequence, t.segment_durations_s):
        primary = TEMPLATE_PRIMARY_CUES[sig].copy()
        segments.append(Segment(
            signal=sig,
            start_s=t_start,
            end_s=t_start + dur,
            primary_cues=primary,
        ))
        t_start += dur
    return Scenario(
        name=f"template_{t.template_id}",
        description=f"Programmatic scenario: {' -> '.join(t.signal_sequence)}",
        duration_s=t_start,
        segments=segments,
    )


def build_scenario_bank(
    n_templates: int, n_seeds: int, ontology: dict,
) -> list[ScenarioRun]:
    """Build the full scenario bank as a list of un-materialized ScenarioRuns.

    Time-series are filled in by calling `generate_bank_run` on each entry.
    """
    bank: list[ScenarioRun] = []
    for tid in range(n_templates):
        template = sample_scenario_template(tid, ontology)
        scenario = _build_scenario_from_template(template)
        for seed in range(n_seeds):
            bank.append(ScenarioRun(
                template_id=tid,
                seed=seed,
                template=template,
                scenario=scenario,
            ))
    return bank


def generate_bank_run(
    run: ScenarioRun, ontology: dict, window_s: float = 2.0,
) -> ScenarioRun:
    """Materialize the time series for a single ScenarioRun (in place).

    Returns the same `run` object with `.time_series`, `.time_axis`,
    `.ground_truth_boundaries_s`, `.ground_truth_boundaries_steps`, and
    `.ground_truth_labels` populated.
    """
    rng = np.random.default_rng(10_000 * run.template_id + run.seed)

    cue_names = get_flat_cue_list(ontology)
    cue_idx = get_cue_index(ontology)
    n_cues = len(cue_names)
    duration_s = float(run.scenario.duration_s)
    n_steps = int(np.ceil(duration_s / window_s))
    t = np.array([(i + 0.5) * window_s for i in range(n_steps)])

    # Build per-segment target activation per cue.
    # Baseline is 0.08 for all cues; primary cues of the segment get their level.
    baseline = 0.08
    signal = np.full((n_steps, n_cues), baseline)

    ramp = 2.5 if run.template.transition_style == "ramped" else 0.1
    for seg_i, seg in enumerate(run.scenario.segments):
        # Build a per-segment "mask" via sigmoid onset/offset
        if seg_i == 0:
            onset = np.ones_like(t)
        else:
            onset = _sigmoid_transition(t, center=seg.start_s, ramp_seconds=ramp)
        if seg_i == len(run.scenario.segments) - 1:
            offset = np.zeros_like(t)
        else:
            offset = _sigmoid_transition(
                t, center=seg.end_s, ramp_seconds=ramp
            )
        mask = onset - offset  # 1 during segment, 0 elsewhere, smooth edges

        for cue_name, target in seg.primary_cues.items():
            if cue_name not in cue_idx:
                continue
            j = cue_idx[cue_name]
            # Additively blend toward target: max preserves earlier segments' activations too
            signal[:, j] = np.maximum(signal[:, j], baseline + (target - baseline) * mask)

    # Beta-distributed per-cue reliability — scales target down and noise up.
    alpha, beta = {
        "beta_2_2": (2.0, 2.0),
        "beta_5_2": (5.0, 2.0),
    }[run.template.noise_profile]
    reliability = 0.5 + 0.5 * rng.beta(alpha, beta, size=n_cues)  # in [0.5, 1.0]
    signal = signal * reliability[np.newaxis, :]

    # Additive Gaussian noise, boosted for low-reliability cues
    noise_sigma = 0.08
    noise_scale = noise_sigma * (1.0 + 0.6 * (1.0 - reliability))
    signal = signal + rng.normal(0.0, noise_scale[np.newaxis, :], size=signal.shape)
    signal = np.clip(signal, 0.0, 1.0)

    run.time_series = signal
    run.time_axis = t
    run.ground_truth_boundaries_s = [seg.start_s for seg in run.scenario.segments[1:]]
    run.ground_truth_boundaries_steps = [int(b / window_s) for b in run.ground_truth_boundaries_s]
    run.ground_truth_labels = [seg.signal for seg in run.scenario.segments]
    return run
