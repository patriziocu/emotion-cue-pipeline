"""Integration test for the ablation harness.

Uses a tiny (2-template × 2-seed = 4-run) bank to keep runtime small.
Rescue LLM is stubbed so no network calls.
"""
from __future__ import annotations

import numpy as np
import pytest

from src.eval import AblationConfig, run_ablation
from src.scenarios import build_scenario_bank, generate_bank_run


class StubLLM:
    def messages_create(self, **kwargs):
        # Always pick the top-1 cascade signal from prompt
        import re
        m = re.search(r"'(\w+)' \(score", str(kwargs))
        top = m.group(1) if m else "joy"
        return {"content": [{"type": "text", "text": f'{{"signal": "{top}", "reason": "stub"}}'}]}


def test_run_ablation_produces_full_grid(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=2, n_seeds=2, ontology=ontology)
    bank = [generate_bank_run(r, ontology) for r in bank]

    cfg = AblationConfig(
        boundary_methods=["fixed_window", "pelt_l2", "pelt_rbf"],
        classification_methods=["flat", "cascade_no_rescue", "cascade_rescue"],
        tolerance_s=2.0,
        fixed_window_s=5.0,
        close_call_delta=0.05,
    )
    results = run_ablation(bank=bank, ontology=ontology, config=cfg, llm_client=StubLLM())

    assert set(results.per_cell.keys()) == {
        (b, c) for b in cfg.boundary_methods for c in cfg.classification_methods
    }
    for cell_key, rows in results.per_cell.items():
        assert len(rows) == 4
        for row in rows:
            assert "boundary_f1" in row
            assert "segment_accuracy" in row
            assert "mean_boundary_error_s" in row


def test_run_ablation_rescue_diagnostics(ontology: dict) -> None:
    bank = build_scenario_bank(n_templates=1, n_seeds=2, ontology=ontology)
    bank = [generate_bank_run(r, ontology) for r in bank]
    cfg = AblationConfig(
        boundary_methods=["pelt_l2"],
        classification_methods=["cascade_rescue"],
        tolerance_s=2.0,
        fixed_window_s=5.0,
        close_call_delta=0.05,
    )
    results = run_ablation(bank=bank, ontology=ontology, config=cfg, llm_client=StubLLM())
    rows = results.per_cell[("pelt_l2", "cascade_rescue")]
    for row in rows:
        assert "rescue_fires" in row
        assert "rescue_flips" in row
        assert row["rescue_fires"] >= row["rescue_flips"]
