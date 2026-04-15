# Cue Disambiguation — Experiment Writeup

A study of whether structured ontology-guided prompting outperforms a
naive single-shot LLM baseline at the task of attributing observable
behavioral cues to the correct emotional signal. The experiment runs on
54 synthetic cue activation vectors stratified across three difficulty
tiers and twelve target signals.

## The Problem

Webcam-based emotion detection systems extract observable cues from
video — facial action units (`brow_furrow`, `eye_widening`,
`lip_corner_pull_up`), vocal features (`pitch_elevation`,
`speech_rate_decrease`, `vocal_tremor`), and postural markers
(`lean_forward`, `crossed_arms`, `fidgeting`). A downstream classifier
then maps that vector of activations onto a discrete emotional signal.

The hard part is that a single cue rarely belongs to a single signal.
`brow_furrow` shows up in anxiety, anger, frustration, and confusion.
`gaze_avoidance` appears in five signals. `lean_back` appears in six.
A flat classifier that sees only "these cues are active, with these
intensities" cannot disambiguate without additional structure: it has
no way to encode that the *absence* of a cue can be more informative
than its presence, or that two signals that share six primary cues
might still be distinguishable by a seventh that one has and the
other lacks.

This experiment tests the hypothesis that exposing the classifier to
an explicit cue-signal ontology — including pairwise discriminator
rules — substantially improves attribution accuracy on cases where
naive cue-counting would mislead.

## The Ontology

The shared artefact underlying everything is `signal_cue_ontology.json`:
a structured definition of 12 emotional signals and 36 behavioral cues
spanning three modalities (16 facial, 12 vocal, 8 postural).

For each signal the ontology provides:

- A short **description** of the affective state.
- A list of **primary cues** — the observables that, when present
  together, are diagnostic of this signal.
- A list of **secondary cues** — supporting evidence, frequently
  present but not definitional.
- A **temporal signature** (`gradual_onset`, `sudden_onset_brief`, etc.)
  and a typical duration range.
- A set of **pairwise discriminators** — short prose rules of the form
  *"X vs Y: X shows ABC, Y shows DEF"* — for every other signal that
  shares non-trivial cue overlap with this one.

A separate `overlap_map` block enumerates the cues that appear in three
or more signals, the canonical sources of classification ambiguity.
Ten of the thirty-six cues fall into this overlap zone — enough that
a non-trivial fraction of any real cue vector will be made up of
ambiguous activations.

The ontology is plain JSON, hand-authored, and small enough that a
domain expert can audit and extend it without retraining anything
downstream. That property is part of the appeal: the disambiguation
logic lives in an inspectable, version-controlled artefact rather than
inside model weights.

## The Two Classifiers

Both classifiers receive the **same input**: a 36-dimensional cue
activation vector with values in [0, 1]. Both are asked the same
question: "which of these 12 signals does this vector represent?"
The only difference is what additional context the prompt provides.

**Baseline.** The vector and the list of signal names. No definitions,
no associations, no rules. The model is left to use its general world
knowledge of emotional expression to interpret the activation pattern.
This is the upper bound on what an off-the-shelf LLM can do without
domain-specific structure.

**Structured.** The same vector, plus the full ontology serialized
into the prompt — descriptions, primary/secondary cue lists, and
pairwise discriminators. The prompt also imposes a short reasoning
protocol: enumerate the top three candidate signals by primary-cue
match count, consult the discriminator rule for each candidate pair,
and explicitly check whether expected cues are absent (since a missing
discriminator cue is strong evidence against a candidate). Output
includes the candidate set, the discriminators applied, and a
final classification with a reasoning chain.

The structured approach can be thought of as a form of in-context
program synthesis: rather than giving the model new weights, we give
it a small executable specification of how to reason over the space.

## Building the Test Set

The test set has 54 cases stratified across three difficulty tiers.
Every one of the 12 signals appears as ground truth at least three
times, so per-signal performance can be inspected in addition to the
aggregate.

### Tier 1 — Clean (12 cases, one per signal)

Programmatically generated. For the target signal, all primary cues
are sampled uniformly from [0.70, 0.90] and all secondary cues from
[0.30, 0.50]. Cues belonging to other signals stay at zero. A small
amount of background noise (two random unrelated cues at low intensity)
is added to keep the vectors from being suspiciously sparse.

These cases test basic competence: can the classifier recognise a
signal when the evidence is unambiguous? They also serve as a sanity
floor — any classifier that struggles here is not worth comparing on
the harder tiers.

### Tier 2 — Ambiguous (21 cases)

Programmatically generated from pairs of signals chosen from the
ontology's discriminator relationships. For each `(primary, rival)`
pair, the generator constructs a vector where:

- **Shared primary cues** (cues that appear in *both* signals' primary
  lists) are sampled high, in [0.60, 0.80]. On their own, these cues
  could justify either label.
- The primary's **unique primary cues** — the ones the rival doesn't
  list — are present but moderate, in [0.40, 0.60].
- The rival's **unique primary cues** are sampled near zero, in
  [0.00, 0.15]. This is the discriminator signal: the cues that
  would confirm the rival are conspicuously absent.

These cases require the classifier to treat absent cues as evidence,
not just discount them. The 21 pairs cover every adjacency in the
discriminator graph: anxiety/fear, anxiety/frustration, confusion/
frustration, sadness/boredom, joy/engagement, anger/frustration,
disgust/contempt, fear/surprise, contempt/boredom, and so on, with
both directions of each pair appearing as ground truth.

### Tier 3 — Adversarial (21 cases, hand-crafted)

Each adversarial case has the form *"looks like X, actually Y"*. The
case is designed so the *majority* of active cues match the wrong
signal X, and the correct attribution Y depends on a small number of
critical cues — either a Y-specific cue that is present, or an
X-specific cue that is conspicuously absent. Each case carries a
written design rationale stating exactly which cues are doing the
discriminating work.

Examples of the adversarial patterns:

- *Looks like anger, actually frustration.* Six of seven anger primary
  cues are high (`brow_furrow`, `eye_narrowing`, `jaw_clench`,
  `volume_increase`...) but the approach posture that defines anger
  (`lean_forward`, `gaze_fixation`, `chin_raise`) is absent. Self-
  touching and sighing — exasperation markers, not directed hostility
  — fill in the gap.
- *Looks like surprise, actually fear.* Onset cues are identical
  (`eye_widening`, `brow_raise`, `jaw_drop`), but the sustained
  threat markers (`shoulder_tension`, `vocal_tremor`, `gaze_fixation`)
  point to fear, and surprise's `open_palms` and quick resolution
  are absent.
- *Looks like boredom, actually contempt.* Shared low-energy
  withdrawal (`eye_narrowing`, `monotone_flattening`, `lean_back`,
  `speech_rate_decrease`) reads as boredom, but contempt's directed
  evaluative markers (`chin_raise`, `lip_tightening`, `gaze_fixation`,
  `crossed_arms`) are all present and boredom's wandering attention
  (gaze avoidance, sighing, fidgeting) is absent.

The adversarial tier is where the discriminator rules earn their
keep. A classifier that scores activated cues without considering
absent ones — or that lacks an explicit framework for "X vs Y, here
is what separates them" — should systematically misclassify these
cases.

### What the design choices mean

The split (12/21/21) is deliberate. The clean tier is the smallest
because it exercises a single capability per case (signal recognition
under no ambiguity); twelve cases give one example per signal, which
is enough to detect catastrophic gaps. The ambiguous and adversarial
tiers are larger because they're where meaningful differentiation
between the two classifiers should appear, and a larger sample makes
the per-tier accuracy estimate stable enough to report.

The mix of programmatic generation (33 cases) and hand-crafted cases
(21) is also deliberate. Programmatic cases keep the design auditable
— anyone can inspect the generator and confirm the construction
respects the ontology. Hand-crafted cases give us the freedom to
construct adversarial patterns whose discriminator dependence is
too specific to encode in a generator.

## Results

| Tier | n | Baseline | Structured |
|---|---|---|---|
| Clean | 12 | 8 (67%) | 12 (100%) |
| Ambiguous | 21 | 11 (52%) | 21 (100%) |
| Adversarial | 21 | 16 (76%) | 21 (100%) |
| **Total** | **54** | **35 (65%)** | **54 (100%)** |

The structured approach correctly classifies every case. The baseline
gets two thirds of the set right but degrades sharply on the
ambiguous tier — the cases where shared-cue saturation is most likely
to anchor the model on a near-neighbour signal.

A few patterns in the per-case breakdown are worth noting:

- **The baseline conflates clusters.** Most baseline failures collapse
  onto a single near-neighbour: `engagement` → `surprise`, `disgust`
  → `contempt`, `boredom` → `sadness`, `fear` → `surprise`. These
  are exactly the pairs the ontology's discriminator rules target.
- **The baseline does *better* on the adversarial tier than on the
  ambiguous tier (76% vs 52%).** This is counterintuitive at first
  glance — the adversarial cases are designed to mislead — but it
  reflects how the two tiers were constructed. Adversarial cases
  have a coherent, hand-crafted "wrong story" the model is meant to
  fall for, but they also have strong individual cues pointing the
  right way; the LLM's general knowledge sometimes catches them.
  Ambiguous cases, by contrast, saturate the model with shared cues
  and then quietly omit the discriminating ones — a failure mode
  that's harder to recover from without an explicit framework for
  treating absent cues as evidence.
- **The structured approach's 100% rate is the headline, but it
  needs context.** A clean sweep on the test set the method was
  designed for is partly a reflection of the test set's structure:
  every adversarial case has, by construction, an ontology-derivable
  resolution. The result confirms that the method does what it
  claims to do. It does not claim to solve emotion classification
  in general, only that ontology-guided reasoning beats naive
  classification on the failure modes of naive classification.

## Limitations and Caveats

**Synthetic vectors only.** All 54 cases are constructed cue vectors,
not extracted from real video. A production system feeds the
classifier with vectors produced by a vision model, which carries its
own noise structure (correlated within-modality errors, per-cue
reliability variance, baseline activations elevated by individual
differences in resting expression). The companion temporal-segmentation
notebook addresses some of this; this experiment does not.

**No genuinely adversarial cases against the structured method.** The
adversarial tier is adversarial against the *baseline*. A more
demanding test would include cases that defeat the structured method
too — for example, two signals whose discriminator cues are *both*
present, requiring resolution by intensity ratio or temporal pattern
rather than by presence/absence. Adding such cases would lower the
structured score below 100% and produce a more credible bound on
the method's value.

**Single-judgment evaluation.** Each case is scored as a categorical
hit or miss against a single ground-truth label. Real affective
states are blends; a classifier that returns "frustration with some
anxiety" is not necessarily wrong when the ground truth is "anxiety
with some frustration." A multi-label or top-k metric would tell a
more nuanced story.

**One model, one prompt template.** Results are reported for a single
LLM (Sonnet) with a single prompt formulation. The size of the
baseline-vs-structured gap is robust to small prompt changes in
spot-checks but should not be assumed to transfer to other models
or substantially different prompt designs without re-evaluation.

## Reproducing the Results

```bash
pip install -r requirements.txt
cp .env.example .env       # fill in ANTHROPIC_API_KEY
jupyter lab notebooks/01_cue_disambiguation.ipynb
```

The notebook executes in 2–3 minutes on a cold cache (108 API calls,
two prompts per case) and re-runs in seconds once `cache/` is
populated. All 54 case definitions, the generator helpers, and the
ontology are checked in; the experiment is fully deterministic given
the same model and the same `.env`.
