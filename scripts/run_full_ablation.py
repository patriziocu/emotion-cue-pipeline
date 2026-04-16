"""Run the full ablation and save results to cache/ablation_results.json.

Usage:
    python3 scripts/run_full_ablation.py [--smoke]

--smoke mode runs a 3-template × 1-seed bank with a stub LLM (no network
calls). Use this to verify end-to-end wiring before the full run.

The full run requires ANTHROPIC_API_KEY in the environment and takes
~5-15 minutes depending on rescue fire rate.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.eval import AblationConfig, run_ablation
from src.ontology import load_ontology
from src.scenarios import build_scenario_bank, generate_bank_run


class _StubLLM:
    """No-network stub — picks the first contender signal from the prompt."""

    def messages_create(self, **kwargs):
        import re
        m = re.search(r"'(\w+)' \(score", str(kwargs))
        top = m.group(1) if m else "joy"
        return {
            "content": [{"type": "text", "text": f'{{"signal": "{top}", "reason": "stub"}}'}]
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run a tiny bank with a stub LLM (no API calls).")
    args = parser.parse_args()

    t0 = time.time()
    ontology = load_ontology()

    if args.smoke:
        n_templates, n_seeds = 3, 1
        client = _StubLLM()
        label = "smoke"
    else:
        # 21 so each adjacency stratum gets exactly 7 templates.
        n_templates, n_seeds = 21, 10
        client = None  # rescue will lazily construct the real Anthropic client
        label = "full"

    print(f"[{label}] Building scenario bank ({n_templates} templates x {n_seeds} seeds)...")
    bank = build_scenario_bank(n_templates=n_templates, n_seeds=n_seeds, ontology=ontology)
    for r in bank:
        generate_bank_run(r, ontology)
    print(f"[{label}] Materialized {len(bank)} runs in {time.time() - t0:.1f}s")

    cfg = AblationConfig()
    t1 = time.time()
    results = run_ablation(bank=bank, ontology=ontology, config=cfg, llm_client=client)
    print(f"[{label}] Ablation complete in {time.time() - t1:.1f}s")

    out = {
        "n_runs": len(bank),
        "mode": label,
        "config": {
            "boundary_methods": cfg.boundary_methods,
            "classification_methods": cfg.classification_methods,
            "tolerance_s": cfg.tolerance_s,
            "fixed_window_s": cfg.fixed_window_s,
            "close_call_delta": cfg.close_call_delta,
        },
        "per_cell": {
            f"{b}|{c}": rows for (b, c), rows in results.per_cell.items()
        },
    }
    out_path = Path(__file__).resolve().parent.parent / "cache" / "ablation_results.json"
    out_path.parent.mkdir(exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"[{label}] Results written to {out_path}")


if __name__ == "__main__":
    main()
