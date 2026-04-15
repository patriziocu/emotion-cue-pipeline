"""Prompt templates for baseline and structured cue-vector classification."""

from __future__ import annotations

import json

from .ontology import get_flat_cue_list


SIGNAL_LIST = [
    "anger", "anxiety", "boredom", "confusion", "contempt",
    "disgust", "engagement", "fear", "frustration", "joy",
    "sadness", "surprise",
]


# ---------------------------------------------------------------------------
# Cue-vector prompts (primary — used in Notebook 1)
# ---------------------------------------------------------------------------

def baseline_vector_prompt(cue_activations: dict[str, float]) -> str:
    """Baseline: classify from a raw cue vector with no ontology guidance."""
    signals = ", ".join(SIGNAL_LIST)
    cue_json = json.dumps(cue_activations, indent=2)

    return f"""\
Given these cue activations detected in a video frame of a person speaking, \
identify the primary emotional signal they are displaying.

Choose exactly one signal from this list:
{signals}

Detected cue activations (0.0 = absent, 1.0 = strongly present):
{cue_json}

Respond ONLY with valid JSON (no markdown, no code fences):
{{"signal": "<signal_name>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}}"""


def structured_vector_prompt(
    cue_activations: dict[str, float],
    ontology: dict,
) -> str:
    """Structured: classify from a cue vector using the full ontology."""
    # Build a compact ontology summary
    ontology_block = ""
    for sig_name, sig_data in sorted(ontology["signals"].items()):
        ontology_block += f"\n### {sig_name}\n"
        ontology_block += f"Description: {sig_data['description']}\n"
        ontology_block += f"Primary cues: {', '.join(sig_data['primary_cues'])}\n"
        if sig_data.get("secondary_cues"):
            ontology_block += f"Secondary cues: {', '.join(sig_data['secondary_cues'])}\n"
        if sig_data.get("discriminators"):
            ontology_block += "Discriminators:\n"
            for pair, rule in sig_data["discriminators"].items():
                ontology_block += f"  {pair}: {rule}\n"

    cue_json = json.dumps(cue_activations, indent=2)

    return f"""\
You are an emotion signal classifier. Given the detected cue activations \
from a video frame and the signal ontology below, identify the primary \
emotional signal.

## Detected Cue Activations
{cue_json}

## Signal Ontology
{ontology_block}

## Process
1. For each signal, check how many of its primary cues are activated \
above 0.4. List the top 3 candidate signals with their primary-cue \
match counts.
2. You MUST consult the discriminator rules for every pair of top \
candidates. Quote the specific discriminator rule and check which cue \
activations satisfy or violate it.
3. Pay close attention to ABSENT cues (activation 0.0 or below 0.2) — \
a primary cue that is absent when the ontology expects it is strong \
evidence AGAINST that signal.
4. Provide your final classification with a step-by-step reasoning chain.

Respond ONLY with valid JSON (no markdown, no code fences):
{{
  "candidates": [
    {{"signal": "<name>", "match_score": <0.0-1.0>}},
    ...
  ],
  "discriminators_applied": [
    "<which_discriminator> — <what_it_resolved>"
  ],
  "final_signal": "<signal_name>",
  "confidence": <0.0-1.0>,
  "reasoning": "<step-by-step explanation>"
}}"""


def structured_vector_prompt_holdout(
    cue_activations: dict[str, float],
    ontology: dict,
    hidden_signal: str,
) -> str:
    """Structured prompt with one signal's discriminator block removed.

    Used by Tier 4 of the v2 disambiguation experiment: tests whether the
    structured method still classifies `hidden_signal` correctly when the
    pairwise rules that would normally resolve it are unavailable. Rules
    in OTHER signals that reference `hidden_signal` (e.g. ``vs_anxiety``)
    are also stripped, so the rule is fully absent in both directions.
    """
    from .synthetic_v2 import ontology_with_holdout

    holdout_ontology = ontology_with_holdout(ontology, hidden_signal)
    return structured_vector_prompt(cue_activations, holdout_ontology)


# ---------------------------------------------------------------------------
# Legacy text-based prompts (kept for reference / Notebook 1 text mode)
# ---------------------------------------------------------------------------

def baseline_prompt(description: str) -> str:
    """Single-shot classification from a text description."""
    signals = ", ".join(SIGNAL_LIST)
    return f"""\
Given this behavioral description of a person in a webcam video, identify \
the primary emotional signal they are displaying.

Choose exactly one signal from this list:
{signals}

Behavioral description:
\"{description}\"

Respond ONLY with valid JSON (no markdown, no code fences):
{{"signal": "<signal_name>", "confidence": <0.0-1.0>, "reasoning": "<brief explanation>"}}"""


def stage1_cue_extraction_prompt(description: str, ontology: dict) -> str:
    """Stage 1: extract cue activations from a behavioral description."""
    cue_list = get_flat_cue_list(ontology)

    facial = [c for c in cue_list if c in ontology["cues"]["facial"]]
    vocal = [c for c in cue_list if c in ontology["cues"]["vocal"]]
    postural = [c for c in cue_list if c in ontology["cues"]["postural"]]

    cue_block = "Facial cues:\n"
    for c in facial:
        cue_block += f"  - {c}\n"
    cue_block += "\nVocal cues:\n"
    for c in vocal:
        cue_block += f"  - {c}\n"
    cue_block += "\nPostural cues:\n"
    for c in postural:
        cue_block += f"  - {c}\n"

    return f"""\
Analyze this behavioral description from a webcam video. For each cue \
listed below, rate its activation level from 0.0 (absent / not described) \
to 1.0 (strongly present / explicitly described).

Only rate cues that are clearly described or strongly implied. Default to \
0.0 for cues not mentioned or not inferable.

Behavioral description:
\"{description}\"

Cues to rate:
{cue_block}
Respond ONLY with valid JSON (no markdown, no code fences) — a flat object \
mapping each cue name to a float:
{{"brow_furrow": 0.0, "brow_raise": 0.0, ...}}"""


def stage2_classification_prompt(
    cue_activations: dict[str, float],
    ontology: dict,
) -> str:
    """Stage 2: classify signal given extracted cues and the full ontology."""
    return structured_vector_prompt(cue_activations, ontology)
