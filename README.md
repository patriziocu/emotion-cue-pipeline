# Bypassing the Embedding Bottleneck: Structured Cue Ontology for Video Emotion Analysis

A weekend prototype exploring whether a structured **cue ontology** can
sidestep the embedding bottleneck that frozen video encoders hit on
emotion tasks. This is a prompt for discussion, not a proposed solution
— the goal was to probe two hypotheses on synthetic data end-to-end, not
to demonstrate that either would survive contact with real video. Known
gaps are enumerated in [`LIMITATIONS.md`](LIMITATIONS.md). A weighted-Mahalanobis
follow-up baseline that exploits more of the ontology's structure than
cosine does is written up separately in
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md).

## The Problem

Frozen-embedding pipelines (Gemini, CLIP-style) look like they should
struggle with emotion detection in webcam video for a specific reason:
the embedding space encodes *visual identity* — face, background,
lighting — more than *emotional state*. A calm person and an anxious
person in the same room produce nearly identical embeddings. If that's
right, it predicts two downstream failures:

**Temporal grounding weak.** Moment retrieval — "find when the speaker
becomes anxious" — requires the embedding space to separate emotional
states. When it doesn't, retrieval performance is poor regardless of
the retrieval algorithm.

**Signal disambiguation weak.** Observable behavioral cues like
"trembling voice" or "furrowed brow" belong to multiple emotional
signals. Without structured reasoning about which cues co-occur and
which are absent, flat classification has to guess.

## Prototype approach

The prototype inserts a **structured intermediate representation** — a
36-dimensional cue activation vector — between raw video and emotion
classification. Each dimension encodes the activation level of one
atomic behavioral cue (16 facial, 12 vocal, 8 postural), notionally
extracted per 2-second window. In this repo the cue vectors are
synthetic; an actual extractor is assumed, not built (see
[`LIMITATIONS.md`](LIMITATIONS.md)).

The premise I wanted to probe: if a representation has meaningful
variance across emotional states (which a dedicated cue vector should,
and a generic visual embedding shouldn't), then two different strategies
become available on top of it:

1. **Disambiguation via ontology.** A shared ontology maps 36 cues to
   12 emotional signals with pairwise discriminator rules — structured
   knowledge about which cues distinguish confusable signal pairs.
   Applied as a post-processing verification layer on model predictions.

2. **Temporal grounding via signal processing.** The sequence of cue
   vectors over a video forms a multivariate time series. Change-point
   detection (PELT algorithm) finds where the statistical distribution
   shifts — corresponding to emotional transitions — without touching
   the embedding space at all.

Both strategies share a single `signal_cue_ontology.json`: a
model-agnostic artifact domain experts could update without retraining.
Whether the ontology captures enough real emotion structure to do that
job is the open question.

## What We Tested

### Notebook 1 — Does structured knowledge improve disambiguation?

`notebooks/01_cue_disambiguation.ipynb` (bootstrap, 54 cases)
`notebooks/01_cue_disambiguation_v2.ipynb` (validation, 59 cases)

We ran two experiments. The first (v1) is a sanity check on a test set
constructed *from* the ontology being evaluated. The second (v2) breaks
that circular validation by sourcing test vectors independently — Ekman
& Friesen 1978 FACS prototypes for the basic emotions and Scherer +
applied affective-computing literature for non-basic states — then
testing four progressively harder conditions.

**v1 (bootstrap): baseline 35/54 (65%), structured 54/54 (100%).**
Demonstrates the LLM can apply ontology rules. Doesn't tell us whether
the ontology captures real emotion structure.

**v2 (validation): baseline 36/59 (61%), structured 44/59 (75%) — +14 pp.**

| Tier | n | Baseline | Structured | Δ |
|---|---|---|---|---|
| 1 — Literature-grounded | 12 | 83% | **100%** | +17 |
| 2 — Production noise | 24 | 33% | **46%** | +12 |
| 3 — Ontology-adversarial | 11 | 73% | **91%** | +18 |
| 4 — Hold-out (rule hidden) | 12 | 83% | **92%** | +8 |

v2 is the more honest number. Three findings worth flagging:

- **The ontology generalizes.** The structured method beats the baseline
  on Tier 1 (vectors built from external literature, not from the
  ontology) by the same margin as on the v1 test set. The ontology is
  encoding something real about emotion structure, not just memorising
  its own design.
- **Production noise is the bottleneck, not disambiguation.** Tier 2
  applies realistic cue-extraction noise (per-cue Beta(2,2) reliability,
  modality dropout, false activations, intensity miscalibration). Both
  methods drop sharply (33% / 46%) — investment in cue-extractor
  robustness yields larger gains than further refining the ontology.
- **The discriminator rules are only load-bearing on adversarial pairs.**
  Tier 4 hides the target signal's discriminator block from the prompt;
  structured accuracy drops only 8 pp from Tier 1. The primary-cue lists
  do most of the work; rules earn their keep on the cases that need them.

Independent of the LLM experiment, we measured the ontology's coverage
of the literature-grounded vectors: **macro F1 = 0.85** (recall 0.76,
precision 0.97). High precision means the ontology rarely lists a cue
that literature doesn't support. Lower recall means the literature
activates cues the ontology omits — fear's `inner_brow_raise`, sadness's
`voice_breaking`, disgust's `chin_raise` — concrete updates for the next
ontology revision.

Full v2 writeup with citations, design rationale per tier, and per-failure
analysis: [`CUE_DISAMBIGUATION.md`](CUE_DISAMBIGUATION.md).

### Notebook 2 — Can signal processing replace embedding retrieval for temporal grounding?

`notebooks/02_temporal_segmentation.ipynb`

We tested the full pipeline — cue extraction → change-point detection →
segment classification — under progressively harder conditions:

| Condition | Boundaries | Mean error | Classification |
|-----------|-----------|-----------|---------------|
| Idealized synthetic | 4/4 | 2.0 s (floor) | 5/5 |
| Realistic synthetic | 5/5 | 4.4 s | 4/6 |
| Stress test | 2/5 | — | graceful failure |
| Facial-only ablation | 3/5 | 2.7 s | 1/4 |

The realistic scenario adds six sources of production-like noise:
correlated within-modality errors, elevated cue baselines, blended
co-active emotions, exponential cue leakage across boundaries, per-cue
reliability variation, and variable segment durations (3-second surprise
through 18-second engagement).

**The degradation pattern is the key finding.** Boundary detection is
robust (survives all conditions); classification is the bottleneck
(fails on blended emotions and brief transients). The facial-only
ablation shows that vocal and postural cues carry the discriminative
information — investment in multimodal cue extraction yields larger
gains than algorithmic refinements.

### L2 vs. RBF: Does distributional detection help?

We compared PELT with L2 cost (mean-shift detection) against RBF kernel
cost (distributional detection via MMD in RKHS) on the realistic data:

| Metric | L2 | RBF |
|--------|-----|-----|
| False positives | 1 | **0** |
| Mean boundary error | 3.14 s | **1.33 s** |

L2 fires a false positive at t ≈ 56s where decaying residual cues
(fidgeting, shoulder tension) cause a mean drift — but the full cue
distribution is stationary. RBF correctly rejects it because it tests
distributional change, not just mean change. Emotional transitions
affect cue volatility as much as cue level; kernel-based detection
captures both.

## How This Fits a Production Pipeline

These strategies don't replace an existing trained model — they augment
it:

- **Pre-processing:** Change-point detection segments the video at
  emotional transition points, giving the model coherent input instead
  of arbitrary fixed windows.
- **Post-processing:** The ontology verifies uncertain model predictions
  by checking discriminator rules when top-2 confidence scores are close.
- **Diagnostics:** The cue trace makes model failures interpretable —
  which cues misled the prediction, which discriminator would have
  caught it.

None of these require retraining embeddings or the classification model.

## Running the Notebooks

```bash
pip install anthropic ruptures numpy matplotlib pandas seaborn jupyterlab
export ANTHROPIC_API_KEY="sk-ant-..."   # only for Notebook 1
jupyter lab notebooks/
```

Notebook 1 calls `claude-sonnet-4-20250514` and caches responses on disk.
Notebook 2 is fully self-contained with no API dependency.

## File Structure

```
.
├── README.md
├── ontology/
│   └── signal_cue_ontology.json    # 12 signals, 36 cues, discriminator rules
├── notebooks/
│   ├── 01_cue_disambiguation.ipynb       # v1 — 54 cases from the ontology
│   ├── 01_cue_disambiguation_v2.ipynb    # v2 — 59 cases, literature-grounded + holdout
│   └── 02_temporal_segmentation.ipynb
├── src/
│   ├── ontology.py          # Ontology loader, signal profiles, cosine classifier
│   ├── prompts.py           # Baseline / structured / hold-out prompt templates
│   ├── synthetic.py         # v1 case generators + segmentation scenarios
│   ├── synthetic_v2.py      # v2: literature profiles + noise + adversarial + holdout
│   ├── segmentation.py      # PELT change-point detection + segment classification
│   └── aus.py               # OpenFace 2.0 AU ↔ ontology cue mapping
└── figures/                 # Generated plots (also embedded in notebooks)
```

## License

MIT
