# Limitations

This prototype runs entirely on synthetic data and is meant to explore
two hypotheses end-to-end, not to demonstrate a deployable pipeline.
The known gaps, in roughly the order they'd bite on real video:

## Cue extraction is assumed, not demonstrated

Every 36-dim cue vector in this repo is synthetic — drawn from
literature prototypes, then perturbed with noise models. No real video
is ever encoded into cues. A production pipeline would need an actual
cue extractor (OpenFace 2.0 + AU-to-cue mapping for the facial
dimensions is sketched in `src/aus.py`; vocal and postural extractors
are not prototyped at all). The quality of that extractor is the
dominant open variable in the whole story.

## Notebook 2's classification is self-referential

NB2's synthetic segments are generated from the ontology's own signal
definitions — the same signals the segment classifier then predicts
against. Boundary detection (change-point on cue distributions) is
robust to this because it operates on statistical change and doesn't
know about signal labels. Classification accuracy is not robust: the
same circularity that made v1 disambiguation look artificially easy
applies here. The classification numbers in NB2 should be read as
"the pipeline wiring works," not "the pipeline classifies well."

## Tier 2 is where the methods actually differ, and n=24 is too few

The three-way comparison on Tier 2 is 8/24 (baseline LLM) / 11/24
(structured LLM) / 16/24 (cosine) / 17/24 (geometric A3). The gap
that matters — cosine's +21 pp over structured LLM — rests on
5/24 cases, with one-sided binomial p ≈ 0.07 against equal accuracy.
Directional but not conclusive. At 24 cases per tier the experiment is
underpowered to resolve effects of the size we care about: a
two-proportion z-test at α = 0.05 / power 0.80 needs roughly ~80-220
cases per arm depending on the gap, about 3-9× the current tier size.
The geometric classifier's +1-case advantage over cosine on T2 is
clearly inside noise and should not be read as a result.

## Tier 3 may reflect Sonnet's world knowledge, not the ontology

Tier 3 cases are deliberately ontology-adversarial (ontology-gap
patterns, primary-cue dropout, minimal activation). Structured LLM
scores 91% on them — higher than Tier 1. One reading is that the
ontology's discriminator rules are load-bearing. An equally plausible
reading is that Sonnet recognizes the patterns from its training
corpus and routes around ontology gaps using general emotion
knowledge. The two readings are only distinguishable with a
discriminator-stripped Tier 3 ablation, which hasn't been run. Cosine
and geometric A3 both hit 91% / 82% on Tier 3 respectively, so the
structured LLM's apparent edge there is already smaller than the
headline v2 Δ suggested.

## The geometric classifier's ablations are not fit — they are defaults

The A0-A3 hyperparameters in `src/geometric.py` (λ = 4 / 1 / 0.25,
α = 0.5, β = 2.0, γ = 1.0, τ = 0.3) are defensible defaults, not
optima. The λ ratios echo psycholinguistic precision-weighting work;
β > α echoes prospect-theory loss-aversion; γ and τ are chosen to make
the coverage gate fire around "half the primary cues present." We
deliberately did not grid-search these on the v2 set, because with
n=59 any grid search would overfit; the γ and (α, β) sensitivity
plots in NB03 show the scorer is broadly flat in the neighbourhood of
those defaults, which is the strongest claim the data supports.

## The RBF-over-L2 recommendation rests on one data point

RBF kernel cost on the realistic scenario avoided a single false
positive that L2 fired at t ≈ 56s. The theoretical argument — MMD in
an RKHS captures distributional change, not just mean shift, and
emotional transitions are plausibly distributional — is stronger than
the one-scenario empirical gap. Don't read the result as "RBF is the
right cost function"; read it as "RBF is worth testing on more
scenarios."

## 30 LLM calls per 60s of video isn't real-time viable

The disambiguation pipeline calls the model once per 2-second window
to extract and classify cues. At 30 calls per minute of video the
latency profile is incompatible with any interactive product and the
token cost is substantial. The picture is softer now that the
zero-LLM cosine and geometric classifiers tie structured LLM at 85%
— **the hot-path disambiguator can be zero-LLM**, with the LLM
reserved for a rescue path on close calls (the
`src/rescue.py` module sketches this). The planned pivot for
boundary detection is Bayesian Online Change-Point Detection
(BOCPD) over a streaming cue extractor — constant-time per update,
no per-window LLM call on the hot path. Not implemented here;
sketched briefly at the end of NB2.

## Simple baselines exist for disambiguation, not yet for segmentation

For disambiguation, two simple baselines have been run and both beat
the structured LLM on bulk accuracy: cosine over signal profiles
(50/59, 85%) in
[`CUE_DISAMBIGUATION.md § Simple baseline comparison`](CUE_DISAMBIGUATION.md#simple-baseline-comparison),
and the weighted-Mahalanobis geometric classifier in
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md) (also 50/59).
Both frame the 85% ceiling as an ontology-design problem rather than
a scorer-tuning one. For temporal segmentation the analogous simple
baseline — sliding-window cue-magnitude thresholding against PELT —
has not been run and would complete the picture. The scenario-bank
ablation harness at `scripts/run_full_ablation.py` + `src/eval.py`
runs a 3 × 3 grid (fixed-window / PELT L2 / PELT RBF) × (flat /
cascade / cascade-with-rescue) across a stratified scenario bank, but
the current results invert the NB02 story (PELT methods
under-segment the bank's tight-boundary scenarios) and need
investigation before any headline numbers are reported from that
harness.

## The full-ablation cascade + rescue path has not been evaluated end-to-end

`src/cascade.py` implements a Russell-circumplex 3-level classifier
(L1 arousal → L2 valence → L3 signal-within-quadrant) and
`src/rescue.py` escalates top-2-close-call cases to an LLM
discriminator prompt. Both are tested unit-wise (`tests/`) and wire
into the ablation harness, but no notebook currently reports
end-to-end cascade+rescue accuracy on the v2 disambiguation set
against cosine / geometric. That comparison is the natural follow-up
experiment and would pin down whether the Russell circumplex adds
discriminative information on top of a flat scorer, or whether the
three-level structure is purely a diagnostic/interpretability
affordance.
