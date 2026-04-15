"""V2 synthetic test set for cue disambiguation.

Designed to break the circular validation problem of v1: in v1 the test
vectors were sampled from the same ontology being evaluated, so a 100%
structured score only proves the LLM can follow the ontology's rules —
not that the ontology captures real emotion structure.

V2 builds four tiers from independent sources:

  Tier 1  Literature-grounded vectors. Built from Ekman/Friesen 1978 FACS
          mappings for the six basic emotions and Scherer's component-process
          model for non-basic affective states. The ontology is NOT consulted
          when authoring these vectors.
  Tier 2  Production-noise variants of Tier 1. Per-cue Beta(2,2) reliability,
          modality dropout, false activations, intensity miscalibration.
  Tier 3  Hand-crafted ontology-adversarial cases: blended emotions with
          dual ground-truth, and ontology-gap cases where the discriminator
          rule actively misleads.
  Tier 4  Hold-out validation. For each signal, the structured prompt is
          run with that signal's discriminators *removed* — testing whether
          the method still classifies correctly when the rule it would have
          consulted is unavailable.

Each generator returns a `dict[str, float]` cue vector keyed by ontology cue
name (the same shape v1 produces), so the existing prompts and scoring code
work unchanged.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Iterable

import numpy as np

from .aus import AU_TO_CUE
from .ontology import get_flat_cue_list, load_ontology


# ---------------------------------------------------------------------------
# Tier 1 — Literature-grounded profiles
# ---------------------------------------------------------------------------
#
# AU combinations for the six basic emotions are taken from Ekman & Friesen
# 1978 (FACS Manual) and Ekman, Friesen & Hager 2002 (FACS Investigator's
# Guide, Table 11-1). We translate AUs through aus.AU_TO_CUE, noting gaps
# where the ontology has no equivalent cue (commented inline).
#
# Non-basic affective states (anxiety, engagement, confusion, frustration,
# contempt, boredom) are sourced from the affective-computing and
# component-process literature cited next to each profile.
#
# Format per profile:
#   facial:    {cue_name: intensity in [0, 1], ...}      derived from AUs
#   vocal:     {cue_name: intensity in [0, 1], ...}      from cited source
#   postural:  {cue_name: intensity in [0, 1], ...}      from cited source
#   citations: list[str]
#   au_gaps:   list[str]   AUs in the literature combo not in AU_TO_CUE


@dataclass
class LiteratureProfile:
    facial: dict[str, float] = field(default_factory=dict)
    vocal: dict[str, float] = field(default_factory=dict)
    postural: dict[str, float] = field(default_factory=dict)
    citations: list[str] = field(default_factory=list)
    au_gaps: list[str] = field(default_factory=list)
    notes: str = ""

    def to_vector(self, cue_names: Iterable[str]) -> dict[str, float]:
        merged: dict[str, float] = {}
        merged.update(self.facial)
        merged.update(self.vocal)
        merged.update(self.postural)
        return {c: float(merged.get(c, 0.0)) for c in cue_names}

    def active_cues(self) -> set[str]:
        return set(self.facial) | set(self.vocal) | set(self.postural)


# Helper: target intensity for a "prototypical" expression. We sit primary
# AUs at 0.75 (clearly above threshold but not maxed), supporting AUs at
# 0.55. Vocal/postural cues are placed at literature-justified levels.
_PRIM = 0.75
_SUPP = 0.55
_MOD = 0.45


LITERATURE_PROFILES: dict[str, LiteratureProfile] = {

    # ── Ekman basic emotions ─────────────────────────────────────────────

    "joy": LiteratureProfile(
        # Ekman & Friesen 1978: AU6 + AU12 (Duchenne smile). AU6 = cheek raiser
        # (orbicularis oculi pars orbitalis) — has no direct ontology cue but
        # `eye_narrowing` (AU7-derived in our map) is the closest visible
        # correlate, since AU6 narrows the palpebral fissure.
        facial={
            "lip_corner_pull_up": _PRIM,   # AU12 (zygomaticus major)
            "eye_narrowing": _SUPP,        # ≈ AU6 surrogate (Duchenne marker)
            "brow_raise": 0.30,            # mild AU2 in spontaneous joy
        },
        # Bachorowski 1999, Banse & Scherer 1996: joy elevates pitch + loudness,
        # increases speech rate.
        vocal={
            "pitch_elevation": _SUPP,
            "volume_increase": _SUPP,
            "speech_rate_increase": _MOD,
        },
        # Wallbott 1998 (postures Table 2): open posture, lean toward.
        postural={
            "open_palms": _MOD,
            "lean_forward": _MOD,
        },
        citations=[
            "Ekman & Friesen 1978 (FACS); Ekman 1992",
            "Bachorowski 1999; Banse & Scherer 1996 (vocal)",
            "Wallbott 1998 (postural)",
        ],
        au_gaps=["AU06"],  # cheek raiser — no ontology cue
        notes="Duchenne smile prototype. AU6 absent from ontology; using "
              "eye_narrowing as visible surrogate.",
    ),

    "sadness": LiteratureProfile(
        # FACS prototype: AU1 + AU4 + AU15 (+ AU17). AU1 inner brow raise,
        # AU4 brow lowerer, AU15 lip corner depressor, AU17 chin raiser.
        facial={
            "inner_brow_raise": _PRIM,    # AU1
            "brow_furrow": _SUPP,         # AU4 (the AU1+AU4 combo)
            "lip_corner_pull_down": _PRIM,  # AU15
            "chin_raise": _MOD,           # AU17
            "gaze_avoidance": _SUPP,      # downcast gaze (Adams & Kleck 2005)
        },
        # Banse & Scherer 1996: low pitch, low volume, slow rate, occasional
        # voice breaking when intensified.
        vocal={
            "pitch_drop": _PRIM,
            "volume_decrease": _PRIM,
            "speech_rate_decrease": _SUPP,
            "voice_breaking": _MOD,
            "sighing": _MOD,
        },
        # Wallbott 1998: collapsed/withdrawn posture.
        postural={
            "lean_back": _MOD,
            "shoulder_tension": 0.20,  # slight slump, not tense
        },
        citations=[
            "Ekman & Friesen 1978; Ekman, Friesen & Hager 2002 (Tab 11-1)",
            "Banse & Scherer 1996 (vocal)",
            "Wallbott 1998 (postural)",
        ],
        au_gaps=[],
    ),

    "anger": LiteratureProfile(
        # FACS prototype: AU4 + AU5 + AU7 + AU23 (+ AU24). AU24 = lip presser
        # (orbicularis oris) — not in AU_TO_CUE; closest ontology cue is
        # `lip_press`, so we map AU23+AU24 onto lip_tightening + lip_press.
        facial={
            "brow_furrow": _PRIM,         # AU4
            "eye_widening": _SUPP,        # AU5 (upper lid raiser — anger glare)
            "eye_narrowing": _SUPP,       # AU7 (lid tightener); co-occurs w/ AU5
            "lip_tightening": _PRIM,      # AU23
            "lip_press": _SUPP,           # ≈ AU24 surrogate
            "jaw_clench": _SUPP,          # documented in Ekman 1992
        },
        # Banse & Scherer 1996: low/dropped pitch with volume increase
        # (assertive dominance), speech rate increase. Note: hot anger is
        # higher-pitched; we model the "cold" assertive prototype.
        vocal={
            "pitch_drop": _MOD,
            "volume_increase": _PRIM,
            "speech_rate_increase": _MOD,
        },
        # Wallbott 1998: forward lean, gaze fixation, chin raise.
        postural={
            "lean_forward": _PRIM,
        },
        citations=[
            "Ekman & Friesen 1978 (FACS prototype)",
            "Banse & Scherer 1996; Scherer 2003 (vocal)",
            "Wallbott 1998 (postural)",
        ],
        au_gaps=["AU24"],  # lip presser — surrogate via lip_press
    ),

    "fear": LiteratureProfile(
        # FACS prototype: AU1 + AU2 + AU4 + AU5 + AU7 + AU20 + AU26.
        # AU20 = lip stretcher (risorius) — surrogate via lip_press. AU26
        # = jaw drop. The 1+2+4 brow combo is the fear-specific raised-
        # plus-furrowed pattern (raised at the inner corners, furrowed
        # between).
        facial={
            "inner_brow_raise": _PRIM,    # AU1
            "brow_raise": _PRIM,          # AU2
            "brow_furrow": _SUPP,         # AU4 (1+2+4 fear brow combo)
            "eye_widening": _PRIM,        # AU5
            "eye_narrowing": 0.30,        # AU7 (mild)
            "lip_press": _SUPP,           # ≈ AU20 surrogate
            "jaw_drop": _SUPP,            # AU26
            "rapid_blinking": _MOD,       # post-startle
        },
        # Banse & Scherer 1996: pitch elevation, vocal tremor, hesitation,
        # voice breaking under intense fear.
        vocal={
            "pitch_elevation": _PRIM,
            "vocal_tremor": _PRIM,
            "speech_hesitation": _SUPP,
        },
        # Wallbott 1998 + Roether et al 2009: withdrawal, shoulder tension,
        # frozen postural carriage.
        postural={
            "lean_back": _SUPP,
            "shoulder_tension": _PRIM,
        },
        citations=[
            "Ekman & Friesen 1978; Ekman 1992 (1+2+4 brow combo)",
            "Banse & Scherer 1996 (vocal)",
            "Wallbott 1998; Roether et al 2009 (postural)",
        ],
        au_gaps=["AU20"],  # lip stretcher — surrogate via lip_press
    ),

    "disgust": LiteratureProfile(
        # FACS prototype: AU9 + AU10 (+ AU15, AU17, AU25). AU10 = upper lip
        # raiser — *not in AU_TO_CUE*; the closest ontology cue is
        # `lip_corner_pull_up`, but that conflates AU10 with AU12 (smile).
        # We mark this as a known ontology gap — the same cue activates for
        # very different signals depending on muscle group, and the ontology
        # cannot tell them apart. We deliberately leave lip_corner_pull_up
        # at 0 here to avoid a spurious "joy" cue.
        facial={
            "nose_wrinkle": _PRIM,         # AU9
            "lip_corner_pull_down": _SUPP,  # AU15
            "chin_raise": _MOD,            # AU17
            "jaw_drop": 0.30,              # AU25 (mild)
            "eye_narrowing": _SUPP,        # ≈ orbital response
        },
        # Banse & Scherer 1996: pitch drop, slow rate.
        vocal={
            "pitch_drop": _SUPP,
            "speech_rate_decrease": _MOD,
        },
        # Rozin et al 1994: physical withdrawal, often crossed arms.
        postural={
            "lean_back": _SUPP,
            "crossed_arms": _MOD,
        },
        citations=[
            "Ekman & Friesen 1978 (AU9 + AU10 prototype)",
            "Rozin et al 1994 (avoidance posture)",
        ],
        au_gaps=["AU10"],  # upper lip raiser — no clean ontology cue
        notes="AU10 (levator labii superioris) has no ontology cue. Using "
              "lip_corner_pull_up as a surrogate would conflate disgust "
              "with smiling, so we omit it.",
    ),

    "surprise": LiteratureProfile(
        # FACS prototype: AU1 + AU2 + AU5 + AU26.
        facial={
            "inner_brow_raise": _PRIM,    # AU1
            "brow_raise": _PRIM,          # AU2
            "eye_widening": _PRIM,        # AU5
            "jaw_drop": _PRIM,            # AU26
            "rapid_blinking": _SUPP,
        },
        # Banse & Scherer 1996: brief pitch elevation, hesitation.
        vocal={
            "pitch_elevation": _PRIM,
            "speech_hesitation": _SUPP,
        },
        # Reisenzein 2000: brief lean back / freeze.
        postural={
            "lean_back": _SUPP,
            "open_palms": _MOD,
        },
        citations=[
            "Ekman & Friesen 1978; Reisenzein 2000",
        ],
        au_gaps=[],
    ),

    # ── Non-basic affective states (Scherer CPM + applied literature) ────

    "anxiety": LiteratureProfile(
        # Mauss & Robinson 2009 review; Harrigan 1985 (self-adaptors);
        # Kreibig 2010 (autonomic arousal). Anxiety is anticipatory threat
        # response — sustained vigilance + restless motor activity.
        facial={
            "brow_furrow": _SUPP,         # vigilance
            "rapid_blinking": _PRIM,      # autonomic arousal
            "gaze_avoidance": _PRIM,      # social monitoring
        },
        # Scherer 2003 + clinical descriptions: pitch raised, faster speech
        # with hesitations / filled pauses, occasional tremor.
        vocal={
            "pitch_elevation": _SUPP,
            "speech_rate_increase": _SUPP,
            "filled_pauses": _PRIM,
            "vocal_tremor": _MOD,
        },
        # Harrigan 1985: self-adaptors (face-touching, hair-touching);
        # generalized motor restlessness.
        postural={
            "fidgeting": _PRIM,
            "self_touching": _PRIM,
            "shoulder_tension": _SUPP,
        },
        citations=[
            "Mauss & Robinson 2009; Kreibig 2010",
            "Harrigan 1985 (self-adaptors)",
            "Scherer 2003 (vocal anxiety markers)",
        ],
        au_gaps=[],
    ),

    "engagement": LiteratureProfile(
        # D'Mello & Graesser 2012 affective states in learning; Sanghvi
        # et al 2011 (postural engagement). Engagement = sustained attention
        # with positive arousal.
        facial={
            "gaze_fixation": _PRIM,
            "brow_raise": _SUPP,          # listener brow flash (Eibl-Eibesfeldt)
            "eye_widening": _SUPP,
            "head_tilt": _MOD,
        },
        vocal={
            "pitch_elevation": _MOD,
            "speech_rate_increase": _MOD,
        },
        postural={
            "lean_forward": _PRIM,        # Sanghvi et al 2011 — primary marker
            "open_palms": _SUPP,
        },
        citations=[
            "D'Mello & Graesser 2012",
            "Sanghvi et al 2011 (postural engagement)",
            "Eibl-Eibesfeldt 1989 (brow flash)",
        ],
        au_gaps=[],
    ),

    "confusion": LiteratureProfile(
        # Craig et al 2008; D'Mello et al 2007 (AutoTutor). Confusion arises
        # when the learner's expectations are violated; characterized by
        # AU4 + AU7 + cognitive-effort markers.
        facial={
            "brow_furrow": _PRIM,         # AU4
            "eye_narrowing": _SUPP,       # AU7
            "head_tilt": _PRIM,
            "lip_press": _MOD,
        },
        vocal={
            "speech_hesitation": _PRIM,
            "filled_pauses": _SUPP,
            "speech_rate_decrease": _SUPP,
        },
        postural={
            "self_touching": _MOD,        # chin / face touching while thinking
        },
        citations=[
            "Craig et al 2008; D'Mello et al 2007 (AutoTutor)",
            "Rozin & Cohen 2003 (confusion vs surprise)",
        ],
        au_gaps=[],
    ),

    "frustration": LiteratureProfile(
        # D'Mello & Graesser 2012; Lisetti & Schiano 2000. Frustration as
        # blocked-goal response: sustained tension + exasperation bursts.
        facial={
            "brow_furrow": _PRIM,
            "lip_press": _PRIM,
            "jaw_clench": _SUPP,
        },
        vocal={
            "sighing": _PRIM,             # exasperation marker
            "filled_pauses": _SUPP,
            "volume_increase": _MOD,      # bursts
        },
        postural={
            "self_touching": _SUPP,       # head-clutching, etc
            "fidgeting": _SUPP,
            "shoulder_tension": _SUPP,
        },
        citations=[
            "D'Mello & Graesser 2012; Lisetti & Schiano 2000",
        ],
        au_gaps=[],
    ),

    "contempt": LiteratureProfile(
        # Ekman & Friesen 1986: AU14 unilateral (dimpler) is the contempt
        # FACS marker — *not in AU_TO_CUE*. There is no cue in the ontology
        # for unilateral lip-corner tightening. The closest available cues
        # are lip_tightening + chin_raise + monotone delivery — which is
        # what the ontology lists, but it cannot encode the asymmetry that
        # actually defines contempt. Marked as a major ontology gap.
        facial={
            "lip_tightening": _PRIM,      # ≈ AU14 surrogate
            "chin_raise": _SUPP,
            "eye_narrowing": _MOD,
        },
        vocal={
            "monotone_flattening": _PRIM,
            "speech_rate_decrease": _MOD,
        },
        postural={
            "lean_back": _SUPP,
            "crossed_arms": _MOD,
        },
        citations=[
            "Ekman & Friesen 1986 (AU14 contempt prototype)",
            "Wagner 2000 (asymmetric facial markers)",
        ],
        au_gaps=["AU14"],  # dimpler — no asymmetry encoding in ontology
        notes="AU14 dimpler (the canonical contempt marker) is unilateral. "
              "Ontology cannot encode asymmetry; lip_tightening is the "
              "least-bad surrogate.",
    ),

    "boredom": LiteratureProfile(
        # D'Mello et al 2008 boredom in learning; Eastwood et al 2012
        # (boredom as attentional disengagement).
        facial={
            "gaze_avoidance": _PRIM,      # gaze wanders
            "eye_narrowing": _MOD,        # half-lidded
        },
        vocal={
            "monotone_flattening": _PRIM,
            "volume_decrease": _SUPP,
            "speech_rate_decrease": _SUPP,
            "sighing": _MOD,              # not exasperated, just disengaged
        },
        postural={
            "lean_back": _PRIM,
            "fidgeting": _SUPP,           # restless under-stimulation
        },
        citations=[
            "D'Mello et al 2008; Eastwood et al 2012",
        ],
        au_gaps=[],
    ),
}


# ---------------------------------------------------------------------------
# Tier 1 — generator
# ---------------------------------------------------------------------------

def make_literature_case(
    signal: str,
    *,
    seed: int,
    ontology: dict | None = None,
    background_low: tuple[float, float] = (0.05, 0.20),
) -> dict:
    """Build a Tier 1 case from the literature-grounded profile.

    Inactive cues sit at low background noise drawn from `background_low`,
    representing baseline activations a real cue extractor would produce
    even when the cue is absent.
    """
    if ontology is None:
        ontology = load_ontology()
    if signal not in LITERATURE_PROFILES:
        raise KeyError(f"no literature profile for signal {signal!r}")

    cue_names = get_flat_cue_list(ontology)
    profile = LITERATURE_PROFILES[signal]
    rng = np.random.default_rng(seed)

    vec: dict[str, float] = {}
    active = profile.active_cues()
    profile_vec = profile.to_vector(cue_names)
    for c in cue_names:
        if c in active:
            # Keep the literature value; add small perturbation (±0.05) so
            # repeated cases aren't bit-identical.
            jitter = rng.uniform(-0.05, 0.05)
            vec[c] = round(float(np.clip(profile_vec[c] + jitter, 0.0, 1.0)), 2)
        else:
            vec[c] = round(float(rng.uniform(*background_low)), 2)

    return {
        "vector": vec,
        "ground_truth": signal,
        "label": f"Tier 1 literature: {signal}",
        "design_rationale": (
            f"Cue values derived from {', '.join(profile.citations)}. "
            f"AU gaps: {profile.au_gaps or 'none'}."
        ),
        "difficulty": "literature",
        "tier": 1,
        "citations": profile.citations,
        "au_gaps": profile.au_gaps,
    }


def all_literature_cases(
    *,
    seed_base: int = 1000,
    ontology: dict | None = None,
) -> list[dict]:
    """One literature-grounded case per signal (12 total)."""
    if ontology is None:
        ontology = load_ontology()
    cases = []
    for i, signal in enumerate(sorted(LITERATURE_PROFILES.keys())):
        c = make_literature_case(signal, seed=seed_base + i, ontology=ontology)
        c["id"] = i + 1
        cases.append(c)
    return cases


# ---------------------------------------------------------------------------
# Tier 2 — Production-noise variants of Tier 1
# ---------------------------------------------------------------------------

# Modality membership (cached on first call)
_MODALITY_CACHE: dict[str, dict[str, str]] = {}


def _modality_of(ontology: dict) -> dict[str, str]:
    key = id(ontology)
    if key in _MODALITY_CACHE:
        return _MODALITY_CACHE[key]
    m: dict[str, str] = {}
    for modality in ("facial", "vocal", "postural"):
        for c in ontology["cues"][modality]:
            m[c] = modality
    _MODALITY_CACHE[key] = m
    return m


def apply_extraction_noise(
    vec: dict[str, float],
    *,
    seed: int,
    ontology: dict | None = None,
    dropout_p: float = 0.30,
    n_false_min: int = 2,
    n_false_max: int = 4,
    false_intensity: tuple[float, float] = (0.30, 0.60),
    miscalibration_sigma: float = 0.20,
    reliability_alpha: float = 2.0,
    reliability_beta: float = 2.0,
) -> dict[str, float]:
    """Apply production-style cue extraction noise to a clean vector.

    Six effects, layered in order:

      1. Per-cue reliability — multiply each activation by a Beta(α, β)
         draw. With α=β=2 the mean is 0.5 and the distribution covers
         [0, 1] — strongly attenuating most cues, a few survive at full
         strength. Models a per-frame VLM with uneven cue detection.
      2. Modality dropout — with probability `dropout_p`, zero out one
         entire modality (e.g. vocal channel offline due to noise).
      3. False activations — add `n_false_min..n_false_max` spurious cue
         activations on currently-inactive cues at `false_intensity`.
      4. Per-modality miscalibration — shift every cue in a modality by
         a Normal(0, miscalibration_sigma) value. Models systematic
         calibration error per detector.
      5. Final clip to [0, 1].
    """
    if ontology is None:
        ontology = load_ontology()
    rng = np.random.default_rng(seed)
    modality = _modality_of(ontology)

    out = {c: float(v) for c, v in vec.items()}

    # 1. Per-cue reliability
    for c in out:
        if out[c] > 0.05:
            r = float(rng.beta(reliability_alpha, reliability_beta))
            out[c] *= r

    # 2. Modality dropout
    if rng.random() < dropout_p:
        dropped = rng.choice(["facial", "vocal", "postural"])
        for c in out:
            if modality.get(c) == dropped:
                out[c] = 0.0

    # 3. False activations
    n_false = int(rng.integers(n_false_min, n_false_max + 1))
    inactive = [c for c, v in out.items() if v < 0.10]
    if inactive and n_false > 0:
        picks = rng.choice(len(inactive), size=min(n_false, len(inactive)),
                           replace=False)
        for idx in picks:
            out[inactive[int(idx)]] = float(rng.uniform(*false_intensity))

    # 4. Per-modality miscalibration
    shifts = {m: float(rng.normal(0.0, miscalibration_sigma))
              for m in ("facial", "vocal", "postural")}
    for c in out:
        out[c] += shifts.get(modality.get(c, ""), 0.0)

    # 5. Clip
    for c in out:
        out[c] = round(float(np.clip(out[c], 0.0, 1.0)), 2)

    return out


def make_noisy_case(
    signal: str,
    variant: int,
    *,
    seed: int,
    ontology: dict | None = None,
) -> dict:
    """Tier 2 case: literature vector run through extraction noise."""
    if ontology is None:
        ontology = load_ontology()
    base = make_literature_case(signal, seed=seed, ontology=ontology)
    noisy_vec = apply_extraction_noise(
        base["vector"], seed=seed + 7919, ontology=ontology
    )
    return {
        "vector": noisy_vec,
        "ground_truth": signal,
        "label": f"Tier 2 noisy [{variant}]: {signal}",
        "design_rationale": (
            "Tier 1 literature vector with per-cue Beta(2,2) reliability, "
            "30% modality dropout, 2-4 false activations at 0.3-0.6, and "
            "per-modality intensity miscalibration σ=0.2."
        ),
        "difficulty": "noisy",
        "tier": 2,
        "base_signal": signal,
        "variant": variant,
    }


def all_noisy_cases(
    *,
    seed_base: int = 2000,
    n_variants: int = 2,
    ontology: dict | None = None,
) -> list[dict]:
    """`n_variants` noisy variants per signal — default 24 cases total."""
    if ontology is None:
        ontology = load_ontology()
    cases = []
    next_id = 1
    for i, signal in enumerate(sorted(LITERATURE_PROFILES.keys())):
        for v in range(n_variants):
            c = make_noisy_case(
                signal, variant=v + 1,
                seed=seed_base + i * 100 + v,
                ontology=ontology,
            )
            c["id"] = next_id
            next_id += 1
            cases.append(c)
    return cases


# ---------------------------------------------------------------------------
# Tier 3 — Hand-crafted ontology-adversarial cases
# ---------------------------------------------------------------------------
#
# Two attack patterns:
#
#  A. Blended emotions with dual ground truth. Either label is acceptable;
#     scoring credits the model when its prediction is in `acceptable_gt`.
#     These are common in real interviews (e.g. nervous excitement).
#
#  B. Ontology-gap cases. Designed so the ontology's discriminator rule
#     actively *misleads*. For example: the anxiety-vs-frustration rule
#     says "frustration includes sighing; anxiety does not." But anxious
#     people sigh too — chronic worry produces resigned sighs. A vector
#     of anxious cues + sighing should be classified anxiety, but the
#     ontology rule pushes the structured classifier toward frustration.
#
# Each Tier 3 case is hand-built; the design rationale explains the trap.


def _vec_from(active: dict[str, float], cue_names: list[str],
              background: tuple[float, float] = (0.05, 0.15),
              seed: int = 0) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    return {
        c: round(float(active[c] if c in active
                       else rng.uniform(*background)), 2)
        for c in cue_names
    }


def all_adversarial_cases(
    *,
    ontology: dict | None = None,
    seed_base: int = 3000,
) -> list[dict]:
    if ontology is None:
        ontology = load_ontology()
    cue_names = get_flat_cue_list(ontology)

    raw: list[dict] = [

        # ── Blended dual-GT cases ────────────────────────────────────────

        {
            "active": {
                # Anxious-excitement (stage fright): pre-performance arousal.
                # Engagement-positive cues + anxiety-arousal cues.
                "lean_forward": 0.65, "gaze_fixation": 0.60,
                "brow_raise": 0.55, "eye_widening": 0.65,
                "pitch_elevation": 0.75, "speech_rate_increase": 0.70,
                "lip_corner_pull_up": 0.40,  # nervous smile
                "fidgeting": 0.65, "self_touching": 0.55,
                "rapid_blinking": 0.55, "filled_pauses": 0.50,
                "shoulder_tension": 0.55,
            },
            "ground_truth": "engagement",
            "acceptable": ["engagement", "anxiety"],
            "label": "Tier 3 blend: anxious-excitement (stage fright)",
            "rationale": (
                "Stage-fright before a presentation: high engagement (forward "
                "lean, fixated gaze, raised pitch) AND anxiety arousal "
                "(fidgeting, self-touching, blinking). Either label is correct."
            ),
        },
        {
            "active": {
                # Angry-sadness (grief with indignation): bereaved survivor
                # feeling cheated.
                "inner_brow_raise": 0.70, "lip_corner_pull_down": 0.65,
                "brow_furrow": 0.65, "eye_narrowing": 0.55,
                "jaw_clench": 0.55, "lip_tightening": 0.50,
                "pitch_drop": 0.65, "volume_decrease": 0.45,
                "voice_breaking": 0.55, "vocal_tremor": 0.50,
                "lean_forward": 0.40,  # confrontation
                "shoulder_tension": 0.60, "gaze_avoidance": 0.40,
            },
            "ground_truth": "sadness",
            "acceptable": ["sadness", "anger"],
            "label": "Tier 3 blend: grief-with-indignation",
            "rationale": (
                "Bereaved person describing what was taken from them: sadness "
                "AU1+AU15 + voice breaking, plus anger AU4+AU23 + jaw clench. "
                "Both signals are simultaneously and genuinely active."
            ),
        },
        {
            "active": {
                # Contemptuous-amusement (smug laugh): asymmetric markers
                # plus joy markers.
                "lip_corner_pull_up": 0.60,    # smile
                "lip_tightening": 0.65,        # contempt asymmetry surrogate
                "eye_narrowing": 0.65,         # could be Duchenne or contempt
                "chin_raise": 0.60,            # contempt
                "pitch_elevation": 0.55,       # amusement
                "volume_increase": 0.40,
                "monotone_flattening": 0.45,   # contempt control
                "lean_back": 0.55,             # contempt
                "crossed_arms": 0.45,
            },
            "ground_truth": "contempt",
            "acceptable": ["contempt", "joy"],
            "label": "Tier 3 blend: contemptuous-amusement (smug)",
            "rationale": (
                "Smug laughter at an outgroup target: AU12 smile + AU14 "
                "asymmetric tightening + chin raise + lean back. The smile "
                "reads as joy but the postural withdrawal + asymmetry mark "
                "contempt."
            ),
        },
        {
            "active": {
                # Embarrassed-amusement (sheepish self-conscious smile):
                # joy markers + gaze avoidance + self-touching.
                "lip_corner_pull_up": 0.70,
                "eye_narrowing": 0.60,         # Duchenne
                "gaze_avoidance": 0.65,        # embarrassment marker
                "self_touching": 0.55,         # face-touching
                "head_tilt": 0.55,             # head-tilt-down (embarrassment)
                "pitch_elevation": 0.50,
                "speech_hesitation": 0.50,
                "shoulder_tension": 0.40,
            },
            "ground_truth": "joy",
            "acceptable": ["joy", "anxiety"],
            "label": "Tier 3 blend: sheepish/embarrassed amusement",
            "rationale": (
                "Self-conscious laughter (Keltner 1995 embarrassment display): "
                "Duchenne smile + gaze aversion + face touching. Ontology has "
                "no 'embarrassment' label, so joy or anxiety are the closest "
                "available approximations."
            ),
        },

        # ── Ontology-gap cases (the discriminator rule misleads) ────────

        {
            "active": {
                # Anxious sighing: chronic worry includes resigned sighs.
                # Discriminator says "frustration includes sighing; anxiety
                # does not" — which is wrong here.
                "brow_furrow": 0.55, "rapid_blinking": 0.65,
                "gaze_avoidance": 0.65,
                "pitch_elevation": 0.55, "speech_rate_increase": 0.60,
                "filled_pauses": 0.65, "vocal_tremor": 0.50,
                "sighing": 0.65,                # the "trap" cue
                "fidgeting": 0.65, "self_touching": 0.65,
                "shoulder_tension": 0.65,
            },
            "ground_truth": "anxiety",
            "acceptable": ["anxiety"],
            "label": "Tier 3 ontology-gap: anxious-sighing",
            "rationale": (
                "All anxiety primaries are present. Sighing is also present, "
                "which the ontology's anxiety-vs-frustration discriminator "
                "rule says is exclusive to frustration. The rule is wrong: "
                "chronic anxiety produces resigned sighs (Vlemincx et al "
                "2013). The structured classifier may follow the bad rule."
            ),
        },
        {
            "active": {
                # Cold/controlled anger: low volume, monotone — not the
                # ontology's "bilateral facial tension + volume increase"
                # prototype. Sounds like contempt by the discriminator rule.
                "brow_furrow": 0.70, "eye_narrowing": 0.60,
                "lip_tightening": 0.70, "jaw_clench": 0.65,
                "monotone_flattening": 0.55,    # the trap — sounds like contempt
                "volume_decrease": 0.45,        # the trap — opposite of rule
                "pitch_drop": 0.65,
                "lean_forward": 0.65,           # anger marker (not contempt)
                "gaze_fixation": 0.65,
            },
            "ground_truth": "anger",
            "acceptable": ["anger"],
            "label": "Tier 3 ontology-gap: cold-controlled-anger",
            "rationale": (
                "'Cold' anger: bilateral facial tension + lean forward + "
                "fixated gaze (Bonanno & Keltner 2004). But voice is "
                "controlled-low rather than the ontology's 'volume increase' "
                "anger prototype. Discriminator vs_anger says 'contempt is "
                "vocally controlled' — exact wrong cue here."
            ),
        },
        {
            "active": {
                # Engaged confusion: lean forward + gaze fixation + brow
                # furrow. Engagement says "lean forward + gaze fixation",
                # confusion says "brow furrow + speech hesitation". Both
                # are genuinely active.
                "brow_furrow": 0.75, "head_tilt": 0.65,
                "gaze_fixation": 0.65,           # engagement, not confusion
                "lean_forward": 0.65,            # engagement, not confusion
                "speech_hesitation": 0.55,       # confusion
                "filled_pauses": 0.55,
                "speech_rate_decrease": 0.50,
                "pitch_elevation": 0.45,
            },
            "ground_truth": "confusion",
            "acceptable": ["confusion", "engagement"],
            "label": "Tier 3 blend: engaged-confusion",
            "rationale": (
                "Active learner working through a hard problem (D'Mello "
                "2012 'productive confusion'). Engagement primaries (lean "
                "forward, gaze fixation) co-occur with confusion primaries "
                "(brow furrow, speech hesitation). Both labels are valid."
            ),
        },
        {
            "active": {
                # Disgust without nose wrinkle: AU9 reliability is low
                # under typical webcam resolution. The ontology's 'vs anger'
                # discriminator hinges on AU9 nose wrinkle being present;
                # if the detector misses it, disgust classification fails.
                "lip_corner_pull_down": 0.65,
                "chin_raise": 0.60,
                "eye_narrowing": 0.65,
                "lean_back": 0.65,
                "crossed_arms": 0.55,
                "pitch_drop": 0.55,
                "speech_rate_decrease": 0.55,
                "gaze_avoidance": 0.50,
                # nose_wrinkle deliberately absent (detector miss)
            },
            "ground_truth": "disgust",
            "acceptable": ["disgust"],
            "label": "Tier 3 ontology-gap: disgust-without-nose-wrinkle",
            "rationale": (
                "Disgust display with the AU9 cue missed by the detector "
                "(common under webcam conditions). Postural withdrawal + "
                "lip corner pull down + chin raise still uniquely identify "
                "disgust, but the ontology's vs_anger and vs_contempt "
                "discriminators both lean on nose_wrinkle being present."
            ),
        },
        {
            "active": {
                # Subtle boredom that looks like contempt: lean back + chin
                # raise + monotone. Boredom can include chin raise (head
                # propping), which the ontology assigns exclusively to
                # contempt.
                "gaze_avoidance": 0.65, "eye_narrowing": 0.55,
                "monotone_flattening": 0.70,
                "speech_rate_decrease": 0.65, "volume_decrease": 0.60,
                "sighing": 0.55,
                "lean_back": 0.70, "fidgeting": 0.55,
                "chin_raise": 0.50,              # the trap — head-propping
            },
            "ground_truth": "boredom",
            "acceptable": ["boredom"],
            "label": "Tier 3 ontology-gap: bored-with-chin-raise",
            "rationale": (
                "Bored listener propping chin on hand. Ontology assigns "
                "chin_raise exclusively to contempt (and the contempt-vs-"
                "boredom discriminator hinges on it), but the cue is "
                "ambiguous — head-propping in boredom looks identical."
            ),
        },
        {
            "active": {
                # Fear without lean back: frozen-in-place fear (Roether et
                # al 2009 'tonic immobility'). Lean_back is the ontology's
                # vs_anxiety discriminator, but here it's absent.
                "inner_brow_raise": 0.70, "brow_raise": 0.75,
                "brow_furrow": 0.55, "eye_widening": 0.85,
                "jaw_drop": 0.55, "lip_press": 0.55,
                "pitch_elevation": 0.70, "vocal_tremor": 0.65,
                "speech_hesitation": 0.60,
                "shoulder_tension": 0.75,
                "rapid_blinking": 0.60,
                # lean_back deliberately absent — frozen, not withdrawing
            },
            "ground_truth": "fear",
            "acceptable": ["fear"],
            "label": "Tier 3 ontology-gap: frozen-fear-no-leanback",
            "rationale": (
                "Tonic-immobility fear response (Roether et al 2009): "
                "person freezes rather than withdraws. All facial/vocal "
                "fear cues present + extreme shoulder tension. Ontology "
                "vs_anxiety rule emphasizes lean_back as discriminator — "
                "absent here. Vector still uniquely fear."
            ),
        },
        {
            "active": {
                # Surprise that doesn't resolve: prolonged surprise after
                # a complex revelation. Ontology says "surprise resolves
                # in seconds", which the temporal feature can't see in a
                # single-vector test.
                "inner_brow_raise": 0.75, "brow_raise": 0.80,
                "eye_widening": 0.80, "jaw_drop": 0.65,
                "pitch_elevation": 0.70, "speech_hesitation": 0.70,
                "rapid_blinking": 0.55, "open_palms": 0.50,
                "lean_back": 0.55,
                "speech_rate_decrease": 0.45,    # processing
            },
            "ground_truth": "surprise",
            "acceptable": ["surprise"],
            "label": "Tier 3 ontology-gap: sustained-surprise",
            "rationale": (
                "Compound surprise reaction (e.g. learning unexpected news). "
                "Surprise primaries strongly active + sustained. Ontology "
                "vs_confusion / vs_fear rules invoke duration, but the "
                "single-vector classifier cannot see duration."
            ),
        },
    ]

    cases = []
    for i, raw_case in enumerate(raw):
        vec = _vec_from(raw_case["active"], cue_names,
                        seed=seed_base + i)
        cases.append({
            "vector": vec,
            "ground_truth": raw_case["ground_truth"],
            "acceptable_predictions": raw_case["acceptable"],
            "label": raw_case["label"],
            "design_rationale": raw_case["rationale"],
            "difficulty": "adversarial",
            "tier": 3,
            "id": i + 1,
        })
    return cases


# ---------------------------------------------------------------------------
# Tier 4 — Hold-out validation
# ---------------------------------------------------------------------------
#
# For each signal, build a Tier-1 (literature-grounded) test case and run it
# through the structured prompt with that signal's discriminators removed.
# This isolates whether the method works because of the specific rules being
# present, or because the ontology's primary-cue lists alone are sufficient.


def all_holdout_cases(
    *,
    seed_base: int = 4000,
    ontology: dict | None = None,
) -> list[dict]:
    if ontology is None:
        ontology = load_ontology()
    cases = []
    for i, signal in enumerate(sorted(LITERATURE_PROFILES.keys())):
        c = make_literature_case(signal, seed=seed_base + i, ontology=ontology)
        cases.append({
            "vector": c["vector"],
            "ground_truth": signal,
            "label": f"Tier 4 hold-out: {signal} (discriminators hidden)",
            "design_rationale": (
                f"Literature vector for {signal!r}; structured prompt is run "
                f"with {signal!r}'s discriminator block removed. Tests whether "
                f"the ontology's primary-cue lists alone suffice when the "
                f"specific pairwise rule is unavailable."
            ),
            "difficulty": "holdout",
            "tier": 4,
            "id": i + 1,
            "hidden_signal": signal,
        })
    return cases


# ---------------------------------------------------------------------------
# Holdout helper for prompts.py
# ---------------------------------------------------------------------------

def ontology_with_holdout(ontology: dict, hidden_signal: str) -> dict:
    """Return a deep copy of `ontology` with `hidden_signal`'s discriminators
    stripped, plus all *other* signals' discriminators that mention it.

    Both directions of the discriminator are removed so the rule is fully
    unavailable to the classifier.
    """
    out = copy.deepcopy(ontology)
    if hidden_signal in out["signals"]:
        out["signals"][hidden_signal].pop("discriminators", None)
    for sig_name, sig_data in out["signals"].items():
        discrim = sig_data.get("discriminators")
        if not discrim:
            continue
        sig_data["discriminators"] = {
            k: v for k, v in discrim.items()
            if k != f"vs_{hidden_signal}"
        }
    return out


# ---------------------------------------------------------------------------
# Coverage diagnostics
# ---------------------------------------------------------------------------

def ontology_coverage_score(
    *,
    ontology: dict | None = None,
    activation_threshold: float = 0.40,
) -> dict:
    """For each signal, what fraction of literature-active cues appear in
    the ontology's primary_cues list, and vice versa.

    Returns a per-signal report and an aggregate score. Low coverage on a
    signal means the literature vector and the ontology disagree about
    which cues define that signal — a finding worth reporting independent
    of the LLM experiment.
    """
    if ontology is None:
        ontology = load_ontology()

    rows: list[dict] = []
    for sig_name in sorted(LITERATURE_PROFILES.keys()):
        profile = LITERATURE_PROFILES[sig_name]
        lit_active = {c for c, v in
                       {**profile.facial, **profile.vocal, **profile.postural}.items()
                       if v >= activation_threshold}
        ont_primary = set(ontology["signals"][sig_name].get("primary_cues", []))

        intersect = lit_active & ont_primary
        recall = len(intersect) / max(len(lit_active), 1)     # of lit, % covered by ont
        precision = len(intersect) / max(len(ont_primary), 1)  # of ont primary, % lit-supported

        rows.append({
            "signal": sig_name,
            "lit_active": sorted(lit_active),
            "ont_primary": sorted(ont_primary),
            "intersection": sorted(intersect),
            "lit_only": sorted(lit_active - ont_primary),
            "ont_only": sorted(ont_primary - lit_active),
            "recall": round(recall, 3),
            "precision": round(precision, 3),
            "f1": round(2 * recall * precision / max(recall + precision, 1e-9), 3),
            "au_gaps": profile.au_gaps,
        })

    macro_recall = float(np.mean([r["recall"] for r in rows]))
    macro_precision = float(np.mean([r["precision"] for r in rows]))
    macro_f1 = float(np.mean([r["f1"] for r in rows]))

    return {
        "per_signal": rows,
        "macro_recall": round(macro_recall, 3),
        "macro_precision": round(macro_precision, 3),
        "macro_f1": round(macro_f1, 3),
    }
