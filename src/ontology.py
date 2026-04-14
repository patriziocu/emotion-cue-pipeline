"""Ontology loader and helpers for the emotion cue ontology."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

ONTOLOGY_PATH = Path(__file__).resolve().parent.parent / "ontology" / "signal_cue_ontology.json"

# Consistent color palette — chosen so adjacent signals in the demo
# scenario (confusion, frustration, anxiety) are visually distinct.
SIGNAL_COLORS: dict[str, str] = {
    "engagement":  "#4477AA",  # blue
    "confusion":   "#EE6677",  # rose
    "frustration": "#228833",  # green
    "anxiety":     "#CCBB44",  # olive/yellow
    "fear":        "#66CCEE",  # cyan
    "anger":       "#AA3377",  # magenta
    "sadness":     "#BBBBBB",  # grey
    "surprise":    "#EE8866",  # orange
    "disgust":     "#44BB99",  # teal
    "contempt":    "#99DDFF",  # light blue
    "joy":         "#FFAABB",  # pink
    "boredom":     "#886644",  # brown
}


def load_ontology(path: Path | str | None = None) -> dict[str, Any]:
    """Load the ontology JSON and return the full dict."""
    path = Path(path) if path else ONTOLOGY_PATH
    with open(path) as f:
        return json.load(f)


def get_flat_cue_list(ontology: dict) -> list[str]:
    """Return all cues as a flat list (consistent modality-grouped ordering)."""
    cues: list[str] = []
    for modality in ["facial", "vocal", "postural"]:
        cues.extend(ontology["cues"][modality])
    return cues


def get_cue_index(ontology: dict) -> dict[str, int]:
    """Map cue name → column index in the time-series matrix."""
    return {cue: i for i, cue in enumerate(get_flat_cue_list(ontology))}


def get_signal_names(ontology: dict) -> list[str]:
    """Return all signal names in a stable order."""
    return sorted(ontology["signals"].keys())


def get_cue_modality(ontology: dict) -> dict[str, str]:
    """Map each cue name to its modality ('facial', 'vocal', 'postural')."""
    mapping: dict[str, str] = {}
    for modality in ["facial", "vocal", "postural"]:
        for cue in ontology["cues"][modality]:
            mapping[cue] = modality
    return mapping


def build_signal_profile(ontology: dict) -> dict[str, np.ndarray]:
    """Build an expected activation profile vector for each signal.

    Primary cues get weight 0.75, secondary cues 0.4, all others 0.1.
    Returns a dict mapping signal name → numpy array of length n_cues.
    """
    cue_list = get_flat_cue_list(ontology)
    cue_idx = get_cue_index(ontology)
    profiles: dict[str, np.ndarray] = {}

    for sig_name, sig_data in ontology["signals"].items():
        profile = np.full(len(cue_list), 0.1)
        for cue in sig_data["primary_cues"]:
            if cue in cue_idx:
                profile[cue_idx[cue]] = 0.75
        for cue in sig_data.get("secondary_cues", []):
            if cue in cue_idx:
                profile[cue_idx[cue]] = 0.4
        profiles[sig_name] = profile

    return profiles


def classify_segment(
    mean_activation: np.ndarray,
    profiles: dict[str, np.ndarray],
    top_k: int = 3,
) -> list[tuple[str, float]]:
    """Classify a segment by cosine similarity to signal profiles.

    Returns top_k (signal_name, similarity) pairs sorted descending.
    """
    norm_a = np.linalg.norm(mean_activation)
    if norm_a < 1e-9:
        return [("unknown", 0.0)]

    scores = []
    for sig_name, profile in profiles.items():
        norm_p = np.linalg.norm(profile)
        if norm_p < 1e-9:
            continue
        sim = float(np.dot(mean_activation, profile) / (norm_a * norm_p))
        scores.append((sig_name, sim))

    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]
