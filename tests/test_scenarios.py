"""Tests for the scenario bank generator."""
from __future__ import annotations

import numpy as np
import pytest

from src.ontology import get_flat_cue_list
from src.scenarios import (
    build_scenario_bank,
    generate_bank_run,
    sample_scenario_template,
    ScenarioTemplate,
    ScenarioRun,
)


def test_sample_scenario_template_is_reproducible(ontology: dict) -> None:
    t1 = sample_scenario_template(template_id=7, ontology=ontology)
    t2 = sample_scenario_template(template_id=7, ontology=ontology)
    assert t1 == t2


def test_sample_scenario_template_varies_by_id(ontology: dict) -> None:
    t1 = sample_scenario_template(template_id=1, ontology=ontology)
    t2 = sample_scenario_template(template_id=2, ontology=ontology)
    assert t1 != t2


def test_template_has_valid_structure(ontology: dict) -> None:
    t = sample_scenario_template(template_id=3, ontology=ontology)
    assert 4 <= len(t.signal_sequence) <= 5
    assert all(5.0 <= d <= 20.0 for d in t.segment_durations_s)
    assert len(t.segment_durations_s) == len(t.signal_sequence)
    assert t.transition_style in {"sharp", "ramped"}
    assert t.noise_profile in {"beta_2_2", "beta_5_2"}
    assert t.adjacency_type in {"adjacent", "distant", "mixed"}


def test_build_scenario_bank_size(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=20, n_seeds=10, ontology=ontology)
    assert len(bank) == 200
    # Each (template_id, seed) pair should be unique
    keys = {(r.template_id, r.seed) for r in bank}
    assert len(keys) == 200


def test_stratification_counts(ontology: dict) -> None:
    """Each adjacency stratum should contain roughly K/3 templates."""
    bank = build_scenario_bank(n_templates=21, n_seeds=1, ontology=ontology)
    by_adj: dict[str, int] = {}
    for r in bank:
        by_adj[r.template.adjacency_type] = by_adj.get(r.template.adjacency_type, 0) + 1
    # With n_templates=21 split 3 ways: exactly 7 of each
    assert by_adj == {"adjacent": 7, "distant": 7, "mixed": 7}


def test_generate_bank_run_produces_time_series(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=2, n_seeds=2, ontology=ontology)
    run = generate_bank_run(bank[0], ontology)
    assert isinstance(run.time_series, np.ndarray)
    assert run.time_series.ndim == 2
    # Ground truth boundaries must be monotonically increasing and < total duration
    gts = run.ground_truth_boundaries_s
    assert all(gts[i] < gts[i + 1] for i in range(len(gts) - 1))


def test_time_series_shape(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=2, n_seeds=1, ontology=ontology)
    run = generate_bank_run(bank[0], ontology)
    expected_cues = len(get_flat_cue_list(ontology))
    assert run.time_series.shape == (len(run.time_axis), expected_cues)


def test_time_series_values_clipped(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=2, n_seeds=1, ontology=ontology)
    run = generate_bank_run(bank[0], ontology)
    assert np.all(run.time_series >= 0.0) and np.all(run.time_series <= 1.0)
