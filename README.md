# Bypassing the Embedding Bottleneck: Structured Cue Ontology for Video Emotion Analysis

A prototype exploring whether a structured **cue ontology** can
sidestep the embedding bottleneck that frozen video encoders hit on
emotion tasks. Meant as a prompt for discussion, not a proposed
solution — the goal was to probe hypotheses on synthetic data end-to-end,
not to demonstrate something that would survive contact with real video.
The known gaps, some of which are substantial, are collected in
[`LIMITATIONS.md`](LIMITATIONS.md).

## The problem

Frozen-embedding pipelines (Gemini, CLIP-style) look like they should
struggle with emotion detection in webcam video for a specific reason:
the embedding space encodes *visual identity* — face, background,
lighting — more than *emotional state*. A calm person and an anxious
person in the same room produce nearly identical embeddings. Two
failures follow.

**Temporal grounding is weak.** Moment retrieval — "find when the
speaker becomes anxious" — needs the embedding space to separate
emotional states. When it doesn't, retrieval fails regardless of the
retrieval algorithm.

**Signal disambiguation is weak.** Observable behavioral cues like
"trembling voice" or "furrowed brow" belong to multiple emotional
signals. Without structured reasoning about which cues co-occur and
which are absent, flat classification has to guess.

## Prototype approach

Insert a **structured intermediate representation** between raw video
and emotion classification: a 36-dimensional cue activation vector
(16 facial, 12 vocal, 8 postural), notionally extracted per 2-second
window. Unlike a generic visual embedding, a dedicated cue vector
should vary meaningfully across emotional states.

Cue vectors in this repo are synthetic. An actual extractor is assumed,
not built — this is the dominant open variable in the whole story (see
[`LIMITATIONS.md`](LIMITATIONS.md)).

On top of that representation, two strategies share one
`signal_cue_ontology.json`: ontology-guided disambiguation (NB01, NB03)
and change-point-based temporal segmentation (NB02). The ontology is a
model-agnostic artifact a domain expert could update without retraining
anything downstream.

## Disambiguation — headline result

v1 was a bootstrap sanity check: test vectors authored from the ontology
being evaluated. Structured LLM scored 100%, which demonstrates the
model can apply ontology rules but doesn't validate the ontology itself.
v2 breaks the circularity with 59 cases across four independently-sourced
tiers — literature-grounded (T1), production noise (T2), ontology-adversarial
(T3), and discriminator-rule hold-out (T4).

| Method | T1 (n=12) | T2 (n=24) | T3 (n=11) | T4 (n=12) | Total |
|---|---|---|---|---|---|
| Baseline LLM                  | 83%  | 33% | 73%  | 83%  | 36/59 (61%) |
| Structured LLM (+discriminators) | 100% | 46% | **91%** | 92%  | 44/59 (75%) |
| **Cosine over signal profiles**   | **100%** | **67%** | **91%** | **100%** | **50/59 (85%)** |

**Most of the discriminative work is the ontology's geometry, not the
LLM's reasoning on top of it.** A zero-parameter cosine classifier over
the ontology's signal profile vectors beats structured LLM reasoning by
10 points. The structured LLM still earns its keep on ontology-adversarial
cases (T3 tie with cosine) and on interpretability — the trace shows
which discriminator fired and why — but the 75% aggregate is below what
the raw geometry already achieves.

### Scope caveat on the cosine number

T1, T4, and the clean half of T2 are built through the same
AU-to-cue dictionary (`src/aus.py`) that the ontology uses to define
its primary cues. That means cosine's 85% is partly measuring
consistency between two authoring passes, not generalisation. On the
less-confounded tiers (T2 noise + T3 adversarial) cosine lands at
74% and structured LLM at 60% — the same ~14-point gap as the
aggregate, so the **comparative** finding is robust to the
confounding; the **absolute** number is inflated. Details in
[`LIMITATIONS.md`](LIMITATIONS.md).

Independent of the classifier experiment, the ontology's coverage of
the literature-grounded vectors scores **macro F1 = 0.85** (recall 0.76,
precision 0.97). The ontology rarely lists cues literature doesn't
support; it omits a few the literature activates — fear's
`inner_brow_raise`, sadness's `voice_breaking`, disgust's `chin_raise`
— which are the concrete updates for a next ontology revision.

Full writeup: [`CUE_DISAMBIGUATION.md`](CUE_DISAMBIGUATION.md).

## Disambiguation — how much further can geometry go?

If geometry already beats LLM reasoning, can **more** of the ontology's
structural information push it further? NB03 tests a weighted-Mahalanobis
scorer with three knobs that cosine ignores: primary-vs-secondary
precision weighting (λ = 4 / 1 / 0.25), asymmetric cost for missing
cues vs. spurious activations (β > α), and a primary-cue coverage term
that gates out signals whose definitional cues mostly aren't firing.

Four ablations (A0 recovers cosine; A1 adds precision; A2 adds
asymmetry; A3 adds coverage) and two sensitivity sweeps:

| Method | T2 (n=24) | Total |
|---|---|---|
| Cosine / A0 (cosine-equivalent) | 67% | 50/59 (85%) |
| A1 (+precision)                 | 67% | 49/59 (83%) |
| A2 (+asymmetry)                 | 63% | 48/59 (81%) |
| A3 (full proposal)              | **71%** | 50/59 (85%) |

**The aggregate ceiling is the prototype, not the scorer.** A3 matches
cosine with a one-case net lift on T2 — well inside binomial noise for
n=24. Precision and asymmetry in isolation actively regress, because
the v2 noise model over-activates engagement's primary cues
(`gaze_fixation`, `lean_forward`, `open_palms` — all generic approach
markers), which high-λ precision weighting then over-rewards. Coverage
rescues this by requiring a signal's primaries to broadly fire, not
just fit tightly. The mechanistic finding is useful: **engagement's
primaries are too generic to discriminate under noise**, and the
leveraged next step is local ontology editing (shrink engagement's
primary list, add anti-cues), not further scorer tuning.

The one piece of the geometric result worth highlighting is
**failure-surface complementarity**: A3 and structured LLM disagree on
different cases. Both T2 cases where structured LLM regresses vs.
baseline are correctly classified by A3; A3's own T2 failures are
engagement over-firing, which the LLM handles. Their disagreement is
a principled **abstain / escalate signal** neither method offers
individually.

Full writeup: [`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md).

## Temporal segmentation

`notebooks/02_temporal_segmentation.ipynb`. PELT change-point detection
on the 30×36 cue time series, followed by per-segment classification.
Tested under progressively harder conditions:

| Condition | Boundaries | Mean error | Classification |
|-----------|-----------|-----------|---------------|
| Idealized synthetic  | 4/4 | 2.0 s (floor) | 5/5 |
| Realistic synthetic  | 5/5 | 4.4 s | 4/6 |
| Stress test          | 2/5 | —     | graceful failure |
| Facial-only ablation | 3/5 | 2.7 s | 1/4 |

The realistic scenario adds six production-like noise sources:
correlated within-modality errors, elevated baselines, blended
co-active emotions, exponential cue leakage across boundaries, per-cue
reliability variation, and variable segment durations (3–18 s).

**Boundary detection is robust; classification is the bottleneck.** The
pattern survives every condition tested. The facial-only ablation
(1/4 classification vs. 4/6 multimodal) shows that vocal and postural
cues carry the discriminative information — which is also the hardest
part to extract reliably in production.

**Circularity caveat**: NB02's synthetic segments are generated from
the ontology's signal definitions, which means the segment classifier
inherits v1's circularity problem. Boundaries (PELT doesn't see
labels) are robust to this; segment classification numbers are
optimistic. See [`LIMITATIONS.md`](LIMITATIONS.md).

### L2 vs. RBF kernel

On the realistic scenario:

| Metric | L2 | RBF |
|---|---|---|
| False positives | 1 | **0** |
| Mean boundary error | 3.14 s | **1.33 s** |

L2 fires a false positive at t ≈ 56 s where decaying residual cues
cause mean drift but the distribution stays stationary. RBF rejects it
via distributional (MMD-in-RKHS) detection. The theoretical argument
is stronger than the one-scenario empirical gap — treat the result as
"worth testing on more scenarios," not a settled recommendation.

## Scenario-bank ablation harness (exploratory)

`src/scenarios.py`, `src/cascade.py`, `src/rescue.py`, `src/eval.py`,
`scripts/run_full_ablation.py`.

Infrastructure for a multi-seed evaluation of NB02 on a stratified
scenario bank, with a 3×3 grid of boundary methods (fixed-window,
PELT L2, PELT RBF) × classification methods (flat cosine, Russell-
circumplex 3-level cascade with/without LLM rescue). Metrics include
boundary F1, segment accuracy, bootstrap CIs, and McNemar comparisons.

The harness runs (a 210-run result is cached in
`cache/ablation_results.json`) but the scenario bank currently surfaces
cases where PELT *under*-segments relative to fixed-window — inverting
the NB02 story. The scenario bank and the NB02 scenarios are not the
same test set, and the inversion needs investigation before any
headline numbers are reported. **Treat this as exploratory**. Tests
for the harness live in `tests/`.

## How this could fit a production pipeline

The strategies here don't replace an existing trained model — they
augment it. None require retraining embeddings or the classification
model.

- **Pre-processing.** Change-point detection segments the video at
  emotional transition points, giving the model coherent input instead
  of arbitrary fixed windows.
- **Post-processing.** The ontology verifies uncertain model
  predictions by checking discriminator rules when top-2 confidence
  scores are close.
- **Diagnostics.** The cue trace makes model failures interpretable —
  which cues misled the prediction, which discriminator would have
  caught it.
- **Disagreement-based abstain.** Geometric classifier and structured
  LLM have non-overlapping failure modes on disambiguation;
  disagreement is a principled escalation signal.

## Running the notebooks

```bash
pip install -r requirements.txt
export ANTHROPIC_API_KEY="sk-ant-..."   # only for Notebook 01
jupyter lab notebooks/
```

- **NB01** calls `claude-sonnet-4-20250514` and caches responses in
  `cache/`. Cold run ~5–10 min; warm reruns are seconds.
- **NB02** is fully self-contained; no API dependency.
- **NB03** requires no API key; runs in under a second against the
  cached v2 test set.

The scenario-bank ablation harness is behind an opt-in script:

```bash
python3 scripts/run_full_ablation.py --smoke   # stub LLM, 3 templates, no network
python3 scripts/run_full_ablation.py           # full run, ~5–15 min + API cost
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
│   └── 03_geometric_classifier.ipynb     # A0–A3 + cosine on the v2 test set
├── src/
│   ├── ontology.py          # Ontology loader, signal profiles, cosine classifier, AV tags
│   ├── prompts.py           # Baseline / structured / hold-out prompt templates
│   ├── synthetic.py         # v1 case generators + segmentation scenarios
│   ├── synthetic_v2.py      # v2: literature profiles + noise + adversarial + holdout
│   ├── segmentation.py      # PELT change-point detection + kneedle penalty auto-tuning
│   ├── geometric.py         # Weighted-Mahalanobis classifier + A0–A3 ablations
│   ├── cascade.py           # Russell-circumplex 3-level cosine cascade
│   ├── rescue.py            # LLM discriminator rescue on cascade close calls
│   ├── scenarios.py         # Stratified scenario bank for NB2 ablation
│   ├── eval.py              # 3×3 boundary × classification ablation harness
│   ├── metrics.py           # Boundary F1, segment accuracy, bootstrap CI, McNemar
│   └── aus.py               # OpenFace 2.0 AU ↔ ontology cue mapping
├── scripts/
│   └── run_full_ablation.py # Full-bank ablation runner (--smoke stubs the LLM)
├── tests/                   # pytest coverage for ontology, metrics, cascade, rescue, scenarios, eval
├── cache/                   # Anthropic response cache + cached ablation results
└── figures/                 # Generated plots (also embedded in notebooks)
```

## License

MIT
