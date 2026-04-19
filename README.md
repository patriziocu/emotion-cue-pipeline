# Bypassing the Embedding Bottleneck: Structured Cue Ontology for Video Emotion Analysis

A weekend prototype exploring whether a structured **cue ontology** can
sidestep the embedding bottleneck that frozen video encoders hit on
emotion tasks. This is a prompt for discussion, not a proposed solution
— the goal was to probe two hypotheses on synthetic data end-to-end, not
to demonstrate that either would survive contact with real video.

**Current headline on the disambiguation task (v2, 59 cases):**

| Method | Accuracy | What it uses |
|---|---|---|
| Baseline LLM (single-shot)                | 36/59 (61%) | Prompt with cue vector + signal list |
| Structured LLM (ontology + discriminator rules) | 44/59 (75%) | Prompt with full ontology |
| **Cosine over signal profiles**           | **50/59 (85%)** | Ontology geometry, no LLM |
| **Weighted Mahalanobis (geometric A3)**   | **50/59 (85%)** | Ontology geometry + structural weights |

**Most of the lift over the naive baseline lives in the ontology itself,
not in LLM reasoning on top of it.** Structured LLM still earns its
keep on ontology-adversarial cases (Tier 3) and on interpretability —
the per-case trace shows which discriminator fired and why — but the
75% aggregate is below what a zero-parameter cosine classifier over the
same ontology hits. The geometric classifier explores how far you can
push this by exploiting more of the ontology's structural information
(primary vs. secondary cues, asymmetric missing-vs-spurious cost,
primary-cue coverage) and tops out at the same 50/59 as cosine with a
**different failure surface** than structured LLM — usable as an
abstain/escalate signal in an ensemble. See
[`CUE_DISAMBIGUATION.md`](CUE_DISAMBIGUATION.md) and
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md) for the full
writeups, [`LIMITATIONS.md`](LIMITATIONS.md) for the known gaps.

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
and a generic visual embedding shouldn't), then several different
strategies become available on top of it:

1. **Disambiguation via ontology-as-geometry.** A shared ontology maps
   36 cues to 12 emotional signals. Each signal has a primary/secondary
   cue list and pairwise discriminator rules. We test three classifier
   families over the same ontology: (a) a baseline LLM seeing only the
   cue vector, (b) a structured LLM seeing the full ontology and its
   discriminator rules, (c) metric-only classifiers — cosine and the
   weighted-Mahalanobis geometric classifier — that never call an LLM.

2. **Temporal grounding via signal processing.** The sequence of cue
   vectors over a video forms a multivariate time series. Change-point
   detection (PELT algorithm, RBF and L2 kernels) finds where the
   statistical distribution shifts — corresponding to emotional
   transitions — without touching the embedding space at all.

All strategies share a single `signal_cue_ontology.json`: a
model-agnostic artifact domain experts could update without retraining.
Whether the ontology captures enough real emotion structure to do that
job is the open question the experiments below probe.

## What we tested

### Notebook 01 — Cue disambiguation, v1 and v2

`notebooks/01_cue_disambiguation.ipynb` (v1 bootstrap, 54 cases)
`notebooks/01_cue_disambiguation_v2.ipynb` (v2 validation, 59 cases)

Two experiments. v1 is a sanity check on a test set constructed *from*
the ontology being evaluated. v2 breaks that circular validation by
sourcing test vectors independently — Ekman & Friesen 1978 FACS
prototypes for the basic emotions and Scherer + applied
affective-computing literature for non-basic states — then testing
four progressively harder conditions.

**v1 (bootstrap): baseline 35/54 (65%), structured 54/54 (100%).**
Demonstrates the LLM can apply ontology rules. Doesn't tell us whether
the ontology captures real emotion structure.

**v2 (validation): baseline 36/59 (61%), structured 44/59 (75%), cosine 50/59 (85%).**

| Tier | n | Baseline LLM | Structured LLM | Cosine |
|---|---|---|---|---|
| 1 — Literature-grounded | 12 | 83% | 100% | **100%** |
| 2 — Production noise | 24 | 33% | 46% | **67%** |
| 3 — Ontology-adversarial | 11 | 73% | **91%** | **91%** |
| 4 — Hold-out (rule hidden) | 12 | 83% | 92% | **100%** |

Three findings worth flagging, updated for the cosine comparison:

- **The ontology generalises.** Every classifier beats the naive LLM
  baseline on Tier 1 (vectors built from external literature, not from
  the ontology). The ontology is encoding something real about emotion
  structure, not just memorising its own design.
- **Most of the gap is ontology geometry, not LLM reasoning.** Cosine
  ties or beats structured LLM on every tier. The `classify_segment`
  function in `src/ontology.py` is a zero-parameter scorer against the
  primary/secondary cue lists — no prompt, no rules, no LLM call —
  and hits 85% overall vs. structured LLM's 75%. The structured-LLM
  advantage lives on ontology-adversarial cases (Tier 3 tie) and in
  interpretability (the candidate set, discriminator rules fired, and
  rationale in the trace), not in bulk accuracy.
- **Production noise is the production bottleneck.** Every method
  drops on Tier 2 (realistic extraction noise: per-cue Beta(2,2)
  reliability, modality dropout, false activations, intensity
  miscalibration). Cosine at 67%, structured LLM at 46%, baseline at
  33%. Investment in cue-extractor robustness yields larger gains
  than further refining the disambiguator.

Independent of the classifier experiment, we measured the ontology's
coverage of the literature-grounded vectors: **macro F1 = 0.85**
(recall 0.76, precision 0.97). High precision means the ontology
rarely lists a cue that literature doesn't support. Lower recall means
the literature activates cues the ontology omits — fear's
`inner_brow_raise`, sadness's `voice_breaking`, disgust's `chin_raise`
— concrete updates for the next ontology revision.

Full v2 writeup with citations, design rationale per tier, and
per-failure analysis: [`CUE_DISAMBIGUATION.md`](CUE_DISAMBIGUATION.md).

### Notebook 03 — Geometric classifier with ontology structural weights

`notebooks/03_geometric_classifier.ipynb`

A follow-up to the cosine comparison that asks: if pure geometry wins,
how much further can geometry go by using **more** of the ontology's
structural information? The geometric scorer is a weighted
Mahalanobis-family distance over the same L2-normalised prototype
cosine uses, with three knobs:

1. **Precision weighting** — primary cues count more than secondary
   more than "other" (λ = 4 / 1 / 0.25).
2. **Asymmetric cost** — missing a primary cue (`β`) costs 4× a mild
   false positive (`α`).
3. **Primary-cue coverage** — multiply the kernel score by
   `coverage^γ`, gating out signals whose primary cues are largely
   absent.

Four ablations isolate each knob. The `γ=0, α=β=1, λ=1` degenerate
case (A0) is argmax-equivalent to cosine. The full proposal (A3) adds
all three knobs.

| Method | T1 (n=12) | T2 (n=24) | T3 (n=11) | T4 (n=12) | Total |
|---|---|---|---|---|---|
| Cosine / A0 (cosine-eq)| 100% | 67% | 91% | 100% | **50/59 (85%)** |
| A1 (+precision)        | 100% | 67% | 82% | 100% | 49/59 (83%) |
| A2 (+asymmetry)        | 100% | 63% | 82% | 100% | 48/59 (81%) |
| A3 (+coverage)         | 100% | **71%** | 82% | 100% | **50/59 (85%)** |

**Three findings from NB03:**

- **The aggregate accuracy ceiling is the prototype, not the scorer.**
  Every method hits 100% on T1 / T4 and all lose the same blended T3
  case. Only T2 separates the methods.
- **Coverage is the only knob that pays off.** A3 vs. A2 flips one T2
  case that's also a structured-LLM regression (case 18, boredom with
  a spurious `nose_wrinkle` spike).
- **The geometric method's failures don't overlap with the LLM's.**
  Both T2 cases where structured LLM regresses vs. baseline LLM are
  correctly classified by A3. A3's own T2 failures cluster on
  engagement over-firing — a prototype-geometry failure the LLM
  doesn't share. This is the substrate for an **abstain/escalate
  ensemble signal** neither method offers individually.

Full writeup, γ and (α, β) sensitivity plots, and per-case failure
analysis: [`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md).

### Notebook 02 — Temporal segmentation

`notebooks/02_temporal_segmentation.ipynb`

Tests the full pipeline — cue extraction → change-point detection →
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
reliability variation, and variable segment durations (3-second
surprise through 18-second engagement).

**The degradation pattern is the key finding.** Boundary detection is
robust (survives all conditions); classification is the bottleneck
(fails on blended emotions and brief transients). The facial-only
ablation shows that vocal and postural cues carry the discriminative
information — investment in multimodal cue extraction yields larger
gains than algorithmic refinements.

### L2 vs. RBF: does distributional detection help?

PELT with L2 cost (mean-shift detection) against RBF kernel cost
(distributional detection via MMD in RKHS) on the realistic scenario:

| Metric | L2 | RBF |
|--------|-----|-----|
| False positives | 1 | **0** |
| Mean boundary error | 3.14 s | **1.33 s** |

L2 fires a false positive at t ≈ 56s where decaying residual cues
(fidgeting, shoulder tension) cause a mean drift — but the full cue
distribution is stationary. RBF correctly rejects it because it tests
distributional change, not just mean change. Emotional transitions
affect cue volatility as much as cue level; kernel-based detection
captures both. The recommendation rests on one scenario; see
[`LIMITATIONS.md`](LIMITATIONS.md).

### Scenario-bank ablation harness (exploratory)

`src/scenarios.py`, `src/cascade.py`, `src/rescue.py`, `src/eval.py`,
`scripts/run_full_ablation.py`

Infrastructure for a more rigorous multi-seed evaluation of Notebook 2
on a stratified scenario bank, with a 3 × 3 grid of boundary methods
(fixed-window, PELT L2, PELT RBF) × classification methods (flat
cosine, cascade with/without LLM rescue). The cascade is a
Russell-circumplex 3-level classifier (L1 arousal → L2 valence → L3
signal within quadrant); the rescue path calls the LLM with a minimal
discriminator-only prompt when the top-2 L3 candidates are within a
close-call delta. Metrics include boundary F1, segment accuracy,
bootstrap CIs, and McNemar comparisons (`src/metrics.py`).

The harness runs (`cache/ablation_results.json` contains a 210-run
full-bank result) but the scenario bank currently surfaces cases where
PELT under-segments relative to fixed-window, inverting the NB02
story. Treat this as exploratory — the scenario bank and the NB02
scenarios are not the same test set and the inversion needs
investigation before any headline numbers are reported. The tests for
the harness live in `tests/`.

## How this fits a production pipeline

These strategies don't replace an existing trained model — they
augment it:

- **Pre-processing:** Change-point detection segments the video at
  emotional transition points, giving the model coherent input instead
  of arbitrary fixed windows.
- **Post-processing:** The ontology verifies uncertain model predictions
  by checking discriminator rules when top-2 confidence scores are close.
- **Diagnostics:** The cue trace makes model failures interpretable —
  which cues misled the prediction, which discriminator would have
  caught it.
- **Disagreement-based abstain.** On disambiguation, the geometric
  classifier and structured LLM have non-overlapping failure modes;
  disagreement is a principled signal for escalating to a human
  reviewer or a more expensive model.

None of these require retraining embeddings or the classification
model.

## Running the notebooks

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."   # only for Notebook 1
jupyter lab notebooks/
```

- Notebook 01 calls `claude-sonnet-4-20250514` and caches responses on
  disk (`cache/`); a cold run is ~5-10 minutes, warm reruns are
  seconds.
- Notebook 02 is fully self-contained with no API dependency.
- Notebook 03 requires no API key; it runs in under a second on the
  cached v2 test set.

The scenario-bank ablation harness is behind an opt-in script:

```bash
python3 scripts/run_full_ablation.py --smoke   # stub LLM, 3 templates, no network
python3 scripts/run_full_ablation.py           # full run, ~5-15 min + API cost
```

## File structure

```
.
├── README.md
├── CUE_DISAMBIGUATION.md          # NB01 writeup: v1 / v2 + cosine baseline
├── GEOMETRIC_CLASSIFIER.md        # NB03 writeup: weighted-Mahalanobis ablations
├── LIMITATIONS.md                 # Known gaps and caveats
├── ontology/
│   └── signal_cue_ontology.json   # 12 signals, 36 cues, discriminators, arousal/valence
├── notebooks/
│   ├── 01_cue_disambiguation.ipynb       # v1 — 54 cases from the ontology
│   ├── 01_cue_disambiguation_v2.ipynb    # v2 — 59 cases, literature + noise + adversarial + holdout
│   ├── 02_temporal_segmentation.ipynb
│   └── 03_geometric_classifier.ipynb     # A0-A3 + cosine on the v2 test set
├── src/
│   ├── ontology.py          # Ontology loader, signal profiles, cosine classifier, AV tags
│   ├── prompts.py           # Baseline / structured / hold-out prompt templates
│   ├── synthetic.py         # v1 case generators + segmentation scenarios
│   ├── synthetic_v2.py      # v2: literature profiles + noise + adversarial + holdout
│   ├── segmentation.py      # PELT change-point detection + kneedle penalty auto-tuning
│   ├── geometric.py         # Weighted-Mahalanobis classifier + A0-A3 ablations
│   ├── cascade.py           # Russell-circumplex 3-level cosine cascade
│   ├── rescue.py            # LLM discriminator rescue on cascade close calls
│   ├── scenarios.py         # Stratified scenario bank for NB2 ablation
│   ├── eval.py              # 3 x 3 boundary x classification ablation harness
│   ├── metrics.py           # Boundary F1, segment accuracy, bootstrap CI, McNemar
│   └── aus.py               # OpenFace 2.0 AU <-> ontology cue mapping
├── scripts/
│   └── run_full_ablation.py # Full-bank ablation runner (--smoke stubs the LLM)
├── tests/                   # pytest coverage for ontology, metrics, cascade, rescue, scenarios, eval
├── cache/                   # Anthropic response cache + cached ablation results
└── figures/                 # Generated plots (also embedded in notebooks)
```

## License

MIT
