# Bypassing the Embedding Bottleneck: Structured Cue Ontology for Video Emotion Analysis

## The Problem

Frozen-embedding pipelines (Gemini, CLIP-style) struggle with emotion
detection in webcam video for a specific reason: the embedding space
encodes *visual identity* — face, background, lighting — not *emotional
state*. A calm person and an anxious person in the same room produce
nearly identical embeddings. This creates two downstream failures:

**Temporal grounding fails.** Moment retrieval — "find when the speaker
becomes anxious" — requires the embedding space to separate emotional
states. When it doesn't, retrieval performance is poor regardless of
the retrieval algorithm.

**Signal disambiguation fails.** Observable behavioral cues like
"trembling voice" or "furrowed brow" belong to multiple emotional
signals. Without structured reasoning about which cues co-occur and
which are absent, flat classification cannot reliably attribute a cue
pattern to its root signal.

## Our Approach

We insert a **structured intermediate representation** — a 36-dimensional
cue activation vector — between raw video and emotion classification.
Each dimension encodes the activation level of one atomic behavioral cue
(16 facial, 12 vocal, 8 postural), extracted per 2-second video window.

Unlike visual embeddings, this representation has meaningful variance
across emotional states. A calm frame and an anxious frame produce very
different cue vectors even when their visual embeddings are identical.

The cue vectors feed two strategies:

1. **Disambiguation via ontology.** A shared ontology maps 36 cues to
   12 emotional signals with pairwise discriminator rules — structured
   knowledge about which cues distinguish confusable signal pairs.
   Applied as a post-processing verification layer on model predictions.

2. **Temporal grounding via signal processing.** The sequence of cue
   vectors over a video forms a multivariate time series. Change-point
   detection (PELT algorithm) finds where the statistical distribution
   shifts — corresponding to emotional transitions — without touching
   the embedding space at all.

Both strategies depend on the same `signal_cue_ontology.json`: a
maintainable, model-agnostic artifact that domain experts can update
without retraining any model.

## What We Tested

### Notebook 1 — Does structured knowledge improve disambiguation?

`notebooks/01_cue_disambiguation.ipynb`

We compared an LLM classifying raw 36-dimensional cue vectors (baseline)
against the same LLM equipped with the ontology's discriminator rules
(structured approach), across **54 synthetic test cases** stratified
into three difficulty tiers (12 clean, 21 ambiguous, 21 adversarial),
with all 12 ontology signals appearing as ground truth at least three
times.

**Result: baseline 35/54 (65%), structured 54/54 (100%).**

| Tier | n | Baseline | Structured |
|---|---|---|---|
| Clean | 12 | 8 (67%) | 12 (100%) |
| Ambiguous | 21 | 11 (52%) | 21 (100%) |
| Adversarial | 21 | 16 (76%) | 21 (100%) |

The baseline fails on cases where confusable signals share their most
salient cues — joy/engagement, engagement/surprise, fear/surprise,
disgust/contempt, boredom/sadness. The structured approach resolves
each by consulting the discriminator rule and checking the presence
or absence of the specific cues that distinguish one signal from the
other.

The most revealing finding: baseline degrades hardest on the
*ambiguous* tier (52%), where shared-cue saturation pulls the model
toward near-neighbour signals and the discriminating cues are simply
absent rather than contradicted. The problem is structural — more
data or larger models won't fix it. You need explicit knowledge of
which cues discriminate, including which absent cues count as
evidence.

Full experiment writeup with test-set construction details,
limitations, and reproduction steps: [`CUE_DISAMBIGUATION.md`](CUE_DISAMBIGUATION.md).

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
│   ├── 01_cue_disambiguation.ipynb
│   └── 02_temporal_segmentation.ipynb
├── src/
│   ├── ontology.py          # Ontology loader, signal profiles, cosine classifier
│   ├── prompts.py           # Baseline + structured prompt templates
│   ├── synthetic.py         # Clean, realistic, and stress-test data generators
│   ├── segmentation.py      # PELT change-point detection + segment classification
│   └── aus.py               # OpenFace 2.0 AU ↔ ontology cue mapping
└── figures/                 # Generated plots (also embedded in notebooks)
```

## License

MIT
