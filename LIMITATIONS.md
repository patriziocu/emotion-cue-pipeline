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

## Tier 2 improvement is directional, not significant

The headline v2 Tier 2 delta is +12 pp (baseline 33% → structured
46%), but that's an 8/24 → 11/24 difference — three cases. Under a
binomial test the one-sided p ≈ 0.19. It points the right direction
but doesn't clear a significance bar. With 24 cases per tier the
experiment is underpowered to resolve a real effect of that size —
a two-proportion z-test at α = 0.05 / power 0.80 needs roughly ~220
cases per arm to detect a 0.33 → 0.46 shift, about 9× the current
tier size.

## Tier 3 may reflect Sonnet's world knowledge, not the ontology

Tier 3 cases are deliberately ontology-adversarial (ontology-gap
patterns, primary-cue dropout, minimal activation). Structured scores
91% on them — higher than Tier 1. One reading is that the ontology's
discriminator rules are load-bearing. An equally plausible reading is
that Sonnet recognizes the patterns from its training corpus and
routes around ontology gaps using general emotion knowledge. The two
readings are only distinguishable with a discriminator-stripped Tier 3
ablation, which hasn't been run.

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
token cost is substantial. The planned pivot is Bayesian Online
Change-Point Detection (BOCPD) over a streaming cue extractor —
constant-time per update, no per-window LLM call on the hot path. Not
implemented here; sketched briefly at the end of NB2.

## No simple baselines for comparison

For disambiguation the cosine comparison has now been run: a cosine
classifier over the ontology's signal profile vectors scores 50/59
(85%) on v2, ahead of structured LLM at 44/59 (75%). That reframes
where the structured-LLM contribution lives — adversarial and
ontology-gap cases and interpretable traces, not bulk accuracy on
ontology-mapped vectors. See
[`CUE_DISAMBIGUATION.md § Simple baseline comparison`](CUE_DISAMBIGUATION.md#simple-baseline-comparison)
for the mechanistic reading. A follow-up weighted-Mahalanobis
classifier that uses primary-vs-secondary precision weights,
asymmetric missing-vs-spurious cost, and primary-cue coverage also
tops out at 50/59 — see
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md), which frames
the remaining ceiling as an ontology-design problem rather than a
scorer-tuning one. For temporal segmentation the analogous simple
baseline — sliding-window cue-magnitude thresholding against PELT —
has not been run and would complete the picture.
