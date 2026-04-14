# Structured Cue Ontology for Video Emotion Analysis

Two-part technical demonstration of strategies for improving emotion
detection in ~1-minute webcam videos, built on a shared behavioral cue
ontology with pairwise discriminator rules.

The project attacks two hard problems that frozen-embedding pipelines
(Gemini, CLIP-style) struggle with:

1. **Cue overlap / signal disambiguation** — observable behavioral cues
   like "trembling voice" belong to multiple emotional signals (fear,
   sadness, anger). Flat classification cannot resolve this without
   structured reasoning over co-occurrence patterns.
2. **Temporal grounding / moment retrieval** — webcam-video embeddings
   are nearly identical across a minute (same person, same background).
   Emotional transitions don't show up in the visual embedding space, so
   retrieval-style moment detection performs poorly.

Both notebooks use the same 36-cue, facial + vocal + postural ontology.
Both are self-contained demos on synthetic data; Notebook 2 also includes
a real-data validation path against CMU-MOSEI OpenFace 2.0 features.

## Notebook 1 — Cue Disambiguation

`notebooks/01_cue_disambiguation.ipynb`

Structured ontology-guided prompting vs. a naive single-shot LLM
baseline on synthetic cue activation vectors (36-D, [0, 1]).

**Headline result:** baseline 5/8, structured 8/8. The three wins are
on adversarial cases where the *majority* of active cues point to the
wrong signal — pairs sharing salient cues (joy/engagement,
engagement/surprise, fear/surprise) — where the ontology's discriminator
rules resolve the ambiguity.

## Notebook 2 — Temporal Segmentation

`notebooks/02_temporal_segmentation.ipynb`

Change-point detection on cue time series as an alternative to
embedding-space moment retrieval. Reframes temporal grounding as a
signal-processing problem.

**Section map:**

| § | Content |
|---|---------|
| 1–6 | Clean/idealised scenario: PELT change-point detection, ontology-based segment classification. Mean boundary error = 2 s (window resolution floor), 5/5 segments correctly classified. |
| 7 | Realistic synthetic generator — correlated within-modality noise, elevated baselines, blended co-active emotions, cue leakage (emotional inertia), per-cue detection reliability. |
| 8 | Pipeline on realistic data — boundary error climbs to 4.4 s, classification drops to 4/6. The gap is the contribution. |
| 9 | Clean-vs-realistic side-by-side hero figure. |
| 10 | Stress-test scenario designed to break the pipeline (2/5 boundaries — fails gracefully). |
| 11 | **L2 vs RBF cost function analysis.** At shared penalty 0.75, L2 fires a false positive at t ≈ 56 s driven by a pure mean-drift in decaying residual cues; the RBF (MMD-in-RKHS) cost correctly rejects it. L2: 7 CPs / 1 FP / 3.14 s error. RBF: 6 CPs / 0 FP / 1.33 s error. |
| 12 | Robustness sweeps — noise level, transition speed. |
| 13 | End-to-end bridge to Notebook 1's ontology classifier. |
| 14 | Real-data validation path against CMU-MOSEI OpenFace 2.0 features (with a synthetic stand-in for offline environments). |
| 15 | Honest limitations, failure-mode analysis, and concrete next steps (learned multi-label classifiers, HMM post-processing, production penalty tuning). |

## Running the Notebooks

```bash
pip install anthropic ruptures numpy matplotlib pandas seaborn jupyterlab
export ANTHROPIC_API_KEY="sk-ant-..."   # only for Notebook 1
jupyter lab notebooks/
```

Notebook 1 calls the Anthropic API (`claude-sonnet-4-20250514`) and
caches responses on disk. Notebook 2 is fully self-contained — no API
dependency.

## Key Findings

- **Cue overlap is the core challenge.** 10 of the 36 cues appear in 4+
  signals. Flat classification cannot disambiguate these without
  structured reasoning over co-occurrence patterns and absent cues.
- **Structured prompting resolves ambiguity.** Discriminator rules
  ("fear shows sustained eye-widening plus shoulder tension; surprise is
  brief and resolves quickly") give the LLM an explicit reasoning frame
  that single-shot classification does not have.
- **Temporal grounding via signal processing works.** PELT on the cue
  time series finds clean-scenario boundaries within one window-width
  (2 s) of ground truth, and cosine similarity to ontology profiles
  classifies all segments correctly.
- **RBF cost beats L2 on noisy data.** Under correlated modality noise
  and exponentially-decaying residual cues, L2 fires false positives on
  pure mean drifts; RBF (nonparametric two-sample testing in a kernel
  feature space) rejects them.
- **The ontology is the shared foundation.** Both notebooks depend on
  the same `signal_cue_ontology.json` — a maintainable, model-agnostic
  artefact domain experts can update without retraining anything.

## File Structure

```
.
├── README.md
├── ontology/
│   └── signal_cue_ontology.json    # Cues, signal profiles, discriminator rules
├── notebooks/
│   ├── 01_cue_disambiguation.ipynb
│   └── 02_temporal_segmentation.ipynb
├── src/
│   ├── ontology.py                 # Ontology loader, signal profiles, cosine classifier
│   ├── prompts.py                  # Baseline + structured prompt templates
│   ├── synthetic.py                # Clean + realistic + stress-test generators
│   ├── segmentation.py             # PELT change-point detection + classification
│   └── aus.py                      # OpenFace 2.0 AU ↔ ontology cue mapping
└── figures/                        # Generated plots (also embedded in notebooks)
```

## License

MIT — see `LICENSE`.
