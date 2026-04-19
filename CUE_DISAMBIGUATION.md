# Cue Disambiguation — Experiment Writeup

A study of whether structured ontology-guided prompting outperforms a
naive single-shot LLM baseline at attributing observable behavioral cues
to the correct emotional signal. The headline experiment (v2) runs on
**59 synthetic cue activation vectors** stratified across four tiers
designed to break the circular validation problem of the bootstrap
experiment (v1).

The original framing was baseline LLM vs. structured LLM. Two simple
baselines added later — a cosine classifier over signal profile vectors
and a weighted-Mahalanobis geometric classifier, both running on the
same ontology but with **no LLM calls** — outperform structured LLM on
bulk accuracy. The real contest on this test set turned out to be
*ontology-as-geometry* vs. *ontology + LLM reasoning*, not
*ontology + reasoning* vs. *no ontology*.

| Experiment | n | Baseline LLM | Structured LLM | Cosine | Geometric (A3) | Headline |
|---|---|---|---|---|---|---|
| v1 bootstrap | 54 | 65% | 100% | — | — | Sanity check only |
| **v2 validation** | **59** | **61%** | **75%** | **85%** | **85%** | See below |

The v2 numbers are the ones to trust. The v1 100% score proves the LLM
can follow if-then instructions over the ontology; v2 isolates whether
the ontology captures real emotion structure when the test set is
authored independently. Full details of the two simple baselines:
[§ Simple baseline comparison](#simple-baseline-comparison) below and
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md).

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

This experiment tests whether exposing the classifier to an explicit
cue-signal ontology — including pairwise discriminator rules —
substantially improves attribution accuracy on cases where naive
cue-counting would mislead.

## The Ontology

The shared artefact is `signal_cue_ontology.json`: a structured
definition of 12 emotional signals and 36 behavioral cues spanning three
modalities (16 facial, 12 vocal, 8 postural).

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
or more signals — the canonical sources of classification ambiguity.
Ten of the thirty-six cues fall into this overlap zone.

The ontology is plain JSON, hand-authored, and small enough that a
domain expert can audit and extend it without retraining anything
downstream. That property is part of the appeal: the disambiguation
logic lives in an inspectable, version-controlled artefact rather than
inside model weights.

## The Classifiers

Three LLM-path classifiers and two zero-LLM baselines all receive the
**same input**: a 36-dimensional cue activation vector with values in
[0, 1]. All are asked the same question — "which of these 12 signals
does this vector represent?" Only what the classifier sees on top of
the vector differs.

**Baseline.** The vector and the list of signal names. No definitions,
no associations, no rules. Upper bound on what an off-the-shelf LLM can
do without domain-specific structure.

**Structured.** The same vector plus the full ontology — descriptions,
primary/secondary cue lists, and pairwise discriminators. The prompt
imposes a short reasoning protocol: enumerate the top three candidate
signals by primary-cue match count, consult the discriminator rule for
each candidate pair, and explicitly check whether expected cues are
absent. Output includes the candidate set, the discriminators applied,
and a final classification with a reasoning chain.

**Structured (hold-out).** Same as structured, but the target signal's
discriminator block is stripped from the prompt — and any `vs_<target>`
rules in *other* signals' discriminator blocks are also removed, so the
rule is fully unavailable in both directions. Used in v2 Tier 4 to test
whether the structured method needs the specific pairwise rule or
whether the ontology's primary-cue lists alone suffice.

The structured approach is a form of in-context program synthesis:
rather than giving the model new weights, we give it a small executable
specification of how to reason over the space.

**Cosine (zero-LLM).** A signal profile vector is constructed from the
ontology (primary cues = 0.75, secondary = 0.40, others = 0.10) for
each of the 12 signals; the classifier returns the argmax of cosine
similarity between the observed vector and these profiles. No prompt,
no rules, no API call. Implemented in `classify_segment` in
`src/ontology.py`.

**Geometric / weighted Mahalanobis (zero-LLM).** A prototype-based
scorer over the same signal profile, with per-cue precision weights
(primary/secondary/other = 4/1/0.25), asymmetric missing-vs-spurious
cost (β=2, α=0.5), and a primary-cue coverage gate
(`coverage^γ * exp(-0.5 * d²)` with γ=1). A0 is argmax-equivalent to
cosine; A1-A3 progressively add structural knobs. Implemented in
`src/geometric.py`; full writeup in
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md).

## Two Experiments

The v1 experiment was built first, with a test set sampled directly
from the ontology: clean cases where one signal's primary cues are
present and others are absent; ambiguous cases where two signals share
their salient cues; adversarial cases hand-crafted to fool a flat
classifier with shared primary cues.

The structured method scored 100% on v1. That result is an existence
proof — the LLM can follow the ontology's rules when given them — but
it also reveals a flaw in the test design. Because the test vectors
were authored from the ontology, the structured method can never
encounter a case where the ontology disagrees with reality. The
baseline-vs-structured gap measured under that design is an upper
bound, not an estimate.

The v2 experiment was built to address this. Its test vectors come
from external literature, are perturbed by a realistic noise model,
include hand-crafted ontology-adversarial cases, and exercise a hold-
out condition where the relevant discriminator rule is absent at
inference time. The v2 design is calibrated to expose where the
structured method fails — not just where it succeeds.

## v1 — Bootstrap Experiment (54 cases)

Three tiers, all generated from the ontology:

- **Clean** (12 cases, one per signal). Primary cues sampled in [0.70,
  0.90], secondary in [0.30, 0.50], rival cues at zero plus a small
  amount of low-level background noise.
- **Ambiguous** (21 cases). Pairs `(primary, rival)` from the
  discriminator graph. Shared primary cues sampled high in [0.60, 0.80];
  primary's distinguishing cues moderate; rival's distinguishing cues
  near zero. Solving requires treating absent cues as evidence.
- **Adversarial** (21 cases, hand-crafted). *"Looks like X, actually
  Y"* — the majority of active cues match the wrong signal; a small
  number of critical cues (present or absent) reveal the true label.
  Each carries a written design rationale.

Result: **baseline 35/54 (65%), structured 54/54 (100%).** The
structured approach swept the test set. The baseline degraded hardest
on the ambiguous tier (52%), where shared-cue saturation pulls the
model toward near-neighbour signals and the discriminating cues are
absent rather than contradicted.

The full v1 results live in
[`notebooks/01_cue_disambiguation.ipynb`](notebooks/01_cue_disambiguation.ipynb).
The narrative below focuses on v2.

## v2 — Validation Experiment (59 cases)

Four tiers, each addressing a question v1 could not answer.

### Tier 1 — Literature-grounded (12 cases, one per signal)

Each vector is built from cited literature without consulting the
ontology. The six basic emotions use Ekman & Friesen 1978 (FACS Manual)
AU prototypes, mapped to ontology cues via `src/aus.py`:

- **Joy:** AU6 + AU12 (Duchenne smile). AU6 is not in the ontology — we
  use `eye_narrowing` as the visible Duchenne surrogate and document
  the gap.
- **Sadness:** AU1 + AU4 + AU15 + AU17.
- **Anger:** AU4 + AU5 + AU7 + AU23 + AU24. AU24 (lip presser) is not
  in the ontology — surrogate via `lip_press`.
- **Fear:** AU1 + AU2 + AU4 + AU5 + AU7 + AU20 + AU26 (the 1+2+4 fear
  brow combo). AU20 (lip stretcher) → `lip_press` surrogate.
- **Disgust:** AU9 + AU10 + AU15 + AU17 + AU25. AU10 (upper lip raiser)
  has no clean ontology cue — using `lip_corner_pull_up` would conflate
  it with smiling, so we mark it as a known gap and omit it.
- **Surprise:** AU1 + AU2 + AU5 + AU26.

Vocal features for the basic emotions follow Banse & Scherer 1996.
Postural features follow Wallbott 1998.

The six non-basic states (anxiety, engagement, confusion, frustration,
contempt, boredom) use the affective-computing literature: D'Mello &
Graesser 2012 for engagement and confusion; Mauss & Robinson 2009 +
Harrigan 1985 for anxiety; Lisetti & Schiano 2000 for frustration;
Ekman & Friesen 1986 for contempt (AU14 dimpler — another ontology
gap, since AU14 is unilateral and the ontology cannot encode
asymmetry); D'Mello et al 2008 for boredom.

Background cues sit at low random activation in [0.05, 0.20]
representing the baseline activations a real cue extractor produces
even on absent cues.

Each profile in `src/synthetic_v2.py` carries inline citations and an
`au_gaps` list flagging AUs the literature names but the ontology
cannot represent. Those gaps are themselves a finding.

### Tier 2 — Production noise (24 cases)

Two variants per signal: the Tier 1 literature vector run through a
noise pipeline that mirrors what a production cue extractor would
produce.

- **Per-cue reliability.** Multiply each activation by a Beta(2, 2)
  draw. Mean 0.5, distribution covers [0, 1] — strongly attenuating
  most cues, a few survive at full strength. Models per-frame VLM
  detection variance.
- **Modality dropout.** With probability 0.30, zero out one entire
  modality (vocal channel offline due to noise; postural occluded by
  framing).
- **False activations.** Add 2–4 spurious cue activations on currently-
  inactive cues at intensity in [0.30, 0.60].
- **Per-modality miscalibration.** Shift every cue in a modality by a
  Normal(0, 0.20) value. Models systematic calibration error per
  detector.

Tier 2 is the closest the synthetic suite gets to production data. A
classifier that scores well on Tier 1 but collapses on Tier 2 only
works on clean inputs.

### Tier 3 — Ontology-adversarial (11 cases, hand-crafted)

Two attack patterns:

**Blended emotions with dual ground truth.** Stage fright
(anxious-excitement), grief-with-indignation (angry-sadness),
contemptuous-amusement (smug laugh), embarrassed-amusement (sheepish
smile), engaged-confusion (productive confusion). Either label is
acceptable; the case is scored correct if the prediction matches any
member of `acceptable_predictions`. These are common in real video and
expose the limits of single-label classification.

**Ontology-gap cases.** Cases where the ontology's discriminator rule
is wrong:

- *Anxious sighing.* All anxiety primaries present + sighing. The
  ontology says "frustration includes sighing; anxiety does not", but
  chronic anxiety produces resigned sighs (Vlemincx et al 2013). The
  rule is wrong here.
- *Cold-controlled anger.* Bilateral facial tension + lean forward, but
  monotone delivery and reduced volume. The ontology's `vs_anger` rule
  for contempt says "contempt is vocally controlled" — exactly the
  wrong cue for cold anger (Bonanno & Keltner 2004).
- *Bored chin-raise.* Listener propping chin on hand. Ontology assigns
  `chin_raise` exclusively to contempt; the cue is ambiguous —
  head-propping in boredom looks identical.
- *Disgust without nose wrinkle.* AU9 missed by the detector (common
  under webcam conditions). Ontology's `vs_anger` and `vs_contempt`
  rules both lean on `nose_wrinkle` being present.
- *Frozen fear.* All fear cues + extreme shoulder tension, but no
  `lean_back`. The `vs_anxiety` rule emphasizes lean_back; tonic
  immobility (Roether et al 2009) is fear without withdrawal.
- *Sustained surprise.* Primaries strongly active and sustained.
  Ontology's discriminators invoke duration ("surprise resolves in
  seconds"), but a single-vector classifier cannot see duration.

Each case has a written design rationale that names the trap.

### Tier 4 — Hold-out (12 cases, one per signal)

For each signal, the structured prompt is run with that signal's
discriminator block removed (and any `vs_<signal>` rules in other
signals' blocks also removed). Test vectors are the Tier 1 literature
vectors. This isolates whether the structured method's accuracy comes
from the discriminator rules specifically, or whether the primary-cue
lists alone are sufficient.

## Ontology Coverage Diagnostic

Before any LLM call, we measure how well the ontology's `primary_cues`
lists agree with the literature-grounded vectors. This is a property of
the *ontology and the literature*, not of Claude — but it sets a ceiling
on what the structured method can do.

**Macro recall = 0.76, precision = 0.97, F1 = 0.85.**

Recall is the fraction of literature-active cues the ontology lists as
primary; precision is the fraction of ontology primary cues the
literature actually activates. The asymmetry is informative: the
ontology rarely lists a cue that literature doesn't support
(precision 0.97), but the literature activates cues the ontology omits
(recall 0.76).

The notable misses, candidates for the next ontology revision:

- **Fear (recall 0.58):** literature activates `inner_brow_raise`,
  `brow_furrow` (the 1+2+4 fear brow combo), `lip_press`, `vocal_tremor`,
  `rapid_blinking` — all canonical Ekman AUs that the ontology's fear
  primary list omits.
- **Sadness (0.64):** literature activates `brow_furrow` (AU4
  co-activation in the 1+4 combo), `chin_raise` (AU17), `sighing`,
  `voice_breaking`. The ontology lists none of these as primary.
- **Disgust (0.62):** literature activates `chin_raise` (AU17),
  `crossed_arms`, `lip_corner_pull_down` (AU15). The ontology
  over-claims `lip_corner_pull_up` for disgust, which is the AU10
  surrogate problem — that cue more naturally reads as joy.
- **Surprise (0.67):** literature activates `inner_brow_raise` (AU1,
  the surprise brow combo), `open_palms`, `rapid_blinking`.

These are not failures of the LLM; they're authoring choices in
`signal_cue_ontology.json` that didn't track Ekman/Scherer literature
closely enough. The diagnostic surfaces them independently of any
classification result.

## Results

| Tier | n | Baseline | Structured | Δ |
|---|---|---|---|---|
| 1 — Literature-grounded | 12 | 10/12 (83%) | **12/12 (100%)** | +17 pp |
| 2 — Production noise | 24 | 8/24 (33%) | **11/24 (46%)** | +12 pp |
| 3 — Ontology-adversarial | 11 | 8/11 (73%) | **10/11 (91%)** | +18 pp |
| 4 — Hold-out (rule hidden) | 12 | 10/12 (83%) | **11/12 (92%)** | +8 pp |
| **Total** | **59** | **36/59 (61%)** | **44/59 (75%)** | **+14 pp** |

**11 structured wins** (baseline wrong, structured right) and **3
structured regressions** (baseline right, structured wrong — 2 on
Tier 2, 1 on Tier 4). The wins cluster on Tier 1 and Tier 3;
regressions cluster on Tier 2 noise where false activations push the
structured prompt to apply the wrong discriminator rule.
Per-case failure mechanism writeups in
[**When the ontology hurts**](#when-the-ontology-hurts) below.

Three findings worth flagging.

**1. The ontology generalizes beyond its training distribution.** Tier 1
vectors are constructed from external literature; the structured
method beats the baseline on them by 17 pp — comparable to the
baseline-vs-structured gap on the v1 ontology-derived test set. The
ontology is encoding something real about emotion structure, not just
memorising its own design. This is the single most important v2 result
and the one v1 could not provide.

**2. Production noise is the bottleneck, not disambiguation.** Both
methods crater on Tier 2: baseline 33%, structured 46%. The structured
gap survives (+12 pp) but accuracy is far below clean-vector levels.
This says investment in cue-extractor robustness yields larger gains
than further refining the ontology — at production noise levels, the
detector is the limit, not the classifier.

**3. The discriminator rules are only load-bearing on adversarial
pairs.** Tier 4 hides the target signal's discriminator block from the
prompt; structured accuracy drops only 8 pp from Tier 1 (100% → 92%).
The primary-cue lists do most of the work. Discriminators earn their
keep on the cases that need them — confusable pairs with shared
primary cues — not as a generic safety net.

The single Tier 3 failure is `bored-with-chin-raise`: the classifier
follows the ontology's `chin_raise → contempt` rule and predicts
contempt. That's the rule being literally correct under the ontology
and substantively wrong about the world. Updating the ontology to
allow `chin_raise` in boredom (head-propping) would resolve it.

## When the ontology hurts

The headline "3 structured regressions" in the summary above pools all
tiers. Two of them sit on Tier 2, and they share a mechanism that
matters for production: **the structured pipeline applies pairwise
discriminator rules to individual cue activations, while the baseline
reasons over the full activation pattern**. When noise lifts a
false-positive cue above threshold and damps a true-positive one, the
rule-based pipeline flips; the pattern-based baseline usually doesn't.

**Case 18 — `boredom` vector, noise variant [2]. Baseline → boredom ✓.
Structured → disgust ✗.** Top activations: `lean_forward 0.59`,
`lean_back 0.50`, `gaze_avoidance 0.42`, `sighing 0.41`,
`brow_furrow 0.40`, `nose_wrinkle 0.37`. The `nose_wrinkle` at 0.37
is a Tier-2 false activation (Beta(2,2) reliability + per-modality
σ=0.2 miscalibration). The structured prompt fires the
`disgust vs boredom` discriminator — "nose wrinkle supports disgust
over boredom despite shared gaze_avoidance and sighing" — treating the
0.37 activation as evidence for the rule. The baseline sees the same
vector, notes that no other disgust-supporting cues are strong, and
lands on boredom from the `lean_back`/`sighing`/`gaze_avoidance`
combo. The rule is literally correct about what `nose_wrinkle` means
in isolation; it's substantively wrong here because the 0.37 is noise.

**Case 19 — `confusion` vector, noise variant [1]. Baseline → confusion ✓.
Structured → surprise ✗.** Top activations: `jaw_drop 0.61`,
`gaze_avoidance 0.59`, `filled_pauses 0.50`, `brow_furrow 0.38`,
`speech_hesitation 0.37`. Surprise's primary-cue list includes
`jaw_drop`, which is over-elevated here as a false activation, while
confusion's canonical `brow_furrow` is noised down to 0.38 (just below
the 0.40 salience cutoff the structured prompt uses as a heuristic).
The structured model counts primary-cues-above-threshold and scores
surprise higher (4/6 vs confusion's 3/6) — a brittle heuristic when
individual cues are noisy. The baseline weighs the full confusion
pattern (hesitation + avoidance + mild brow furrow + head tilt) holistically
and gets it right.

**Count note.** The task brief flagged "likely 3" T2 regressions; the
actual count is 2. The third regression is on Tier 4 (`case 59`,
surprise → fear when the surprise discriminator is hidden) — different
mechanism (missing-rule fallback rather than noise-induced rule fire),
so it's not listed here.

The production reading: discriminator rules are double-edged on noisy
cue vectors. On clean vectors they correctly force attention to
distinguishing features; on noisy vectors they let a single mis-fired
cue override the rest of the pattern. A cue-extractor that emits
confidence scores (so the prompt could ignore sub-confidence cues)
would mitigate this; a purely thresholded input won't.

## Anxiety as a baseline attractor

Baseline errors have a strong skew toward one label. Of the 23 baseline
misclassifications, **10 predict anxiety (43%)** — far more than any
other label. The pattern is concentrated in the two noise-dominated
tiers:

| Tier | Baseline errors | → anxiety | Structured errors | → anxiety |
|---|---|---|---|---|
| 1 — Literature-grounded | 2 | 0 (0%) | 0 | — |
| 2 — Production noise | 16 | **9 (56%)** | 13 | 2 (15%) |
| 3 — Ontology-adversarial | 3 | 1 (33%) | 1 | 0 (0%) |
| 4 — Hold-out (rule hidden) | 2 | 0 (0%) | 1 | 0 (0%) |
| **Total** | **23** | **10 (43%)** | **15** | **2 (13%)** |

The baseline's 10 anxiety predictions cover eight distinct ground
truths (boredom, confusion, engagement, fear ×2, frustration ×2,
sadness, surprise, fear) — it's a catch-all "something's off" label,
not a confusion with any single other signal. The structured pipeline
cuts the rate by more than 3× (43% → 13%) and eliminates it entirely
outside Tier 2.

Both mechanisms plausibly contribute. Anxiety shares primary cues with
fear (`shoulder_tension`, `pitch_elevation`), frustration
(`self_touching`, `fidgeting`), confusion (`speech_hesitation`,
`filled_pauses`), and stress (all three high-arousal negative signals),
so genuinely ambiguous T2 vectors with partial activations from
multiple signals do sit close to the anxiety profile — this is the
structural overlap story. But the baseline also has a prior: anxiety is
the highest-frequency general-distress label in the LLM's training
data ("nervous", "stressed", "worried" all map there), so when the
prompt provides no disambiguation structure the model defaults to it
under uncertainty. The structured prompt's discriminator rules force
the model to check specific cues before committing, which is what
knocks the rate down — consistent with "both, but the LLM prior is the
easier one for the ontology to suppress."

## Simple baseline comparison

A cosine classifier sits under `classify_segment` in `src/ontology.py`:
for each signal, build a profile vector (primary cues = 0.75, secondary
= 0.40, all others = 0.10), then score a case by cosine similarity
against all 12 profiles and take the argmax. No LLM, no prompting, no
discriminator rules.

| Tier | n | Cosine | Baseline LLM | Structured LLM |
|---|---|---|---|---|
| 1 — Literature-grounded | 12 | **12/12 (100%)** | 10/12 (83%) | **12/12 (100%)** |
| 2 — Production noise | 24 | **16/24 (67%)** | 8/24 (33%) | 11/24 (46%) |
| 3 — Ontology-adversarial | 11 | 10/11 (91%) | 8/11 (73%) | **10/11 (91%)** |
| 4 — Hold-out (rule hidden) | 12 | **12/12 (100%)** | 10/12 (83%) | 11/12 (92%) |
| **Total** | **59** | **50/59 (85%)** | 36/59 (61%) | 44/59 (75%) |

Cosine beats both LLM variants overall and ties or wins on every tier.
The gap is largest on Tier 2 (cosine 67% vs structured 46%, +21 pp).

**Why cosine wins here.** The first thing to get right is that cosine
is not an ontology-free baseline. The profile vectors it scores
against are an ontology artefact — primary/secondary cue lists from
`signal_cue_ontology.json` projected into a fixed-weight 36-dim
vector. What cosine removes isn't the ontology; it's the LLM sitting
on top of the ontology. The correct framing of the comparison is
*ontology geometry with nothing else* versus *ontology geometry plus
LLM reasoning*. Given that framing, Tier 1 and Tier 4 are the expected
outcome, not a surprise: both tiers are built from the same
AU-to-cue dictionary in `src/aus.py` that the ontology itself uses to
define primary cues, so the test vectors land in the ontology's native
geometry by construction. Signal profiles separate them cleanly
because the encoder and the decoder share a dictionary. The LLM's
discriminator rules, meanwhile, are triggered by cue activations
crossing thresholds one cue at a time. On clean vectors every primary
cue is near 1.0 and the non-primaries are near 0.0 — ambiguity is low,
discriminators barely fire, and the LLM's net contribution reduces to
the same primary-cue matching that cosine already scores against
geometrically. Rules become load-bearing exactly when primary-cue
matching breaks down: noisy activations (Tier 2), single-cue dropout
and ontology-gap patterns (Tier 3 adversarial), missing discriminator
rules (Tier 4). That's where the +18 pp structured-over-baseline-LLM
lift on Tier 3 and the +12 pp lift on Tier 2 live — and, on Tier 2, it
still isn't enough to catch cosine.

**What this does not mean.** It doesn't mean the ontology contributes
less than it appeared to. The ontology *is* the cosine baseline;
stripping the profile vectors leaves nothing to score against. Credit
that earlier read as "the ontology plus LLM reasoning" now shifts
toward the ontology itself, but none of it leaves the ontology
column. It also doesn't mean LLM reasoning adds zero value — it means
zero NET value on clean, ontology-mapped synthetic vectors at this
scale. Whether it earns its cost on production-noisy inputs,
multi-label cases, or out-of-distribution cues is a separate question
59 vectors can't fully resolve. And it doesn't mean cosine ships.
Cosine has no mechanism for treating an absent cue as evidence,
handling modality dropout beyond what the fixed profile weights
happen to separate, or doing anything at all when the input pattern
isn't a good match for *any* profile. Its 67% on Tier 2 is better
than structured LLM's 46%, but both are a long way from
production-acceptable; the Tier 2 ceiling is the real production
story, not the cosine-vs-LLM margin above it.

**Where the ontology-plus-LLM contribution lives.** Two places,
neither of them headline bulk accuracy. The first is adversarial and
ambiguous-case handling: Tier 3 is the only tier where cosine's lead
over structured LLM closes to zero (91% vs 91%), and structured's
individual wins there are on ontology-gap cases where the classifier
has to reason about which discriminator still applies when the
expected primary cue is absent — the cold-controlled anger and
disgust-without-nose-wrinkle patterns, where geometric similarity
alone has no answer. The second is interpretability. Structured
output carries the candidate set considered, the discriminator rules
applied with their rationales, and the specific cues that tipped the
decision; cosine emits an argmax. For a domain expert auditing or
updating the ontology — the whole point of keeping cue-signal
mappings in an editable JSON — the structured trace is the usable
one. That's not an accuracy property and doesn't show up in the
results table, but it's where the ontology-plus-LLM architecture does
work cosine cannot. See
[`LIMITATIONS.md`](LIMITATIONS.md#no-simple-baselines-for-comparison).

A follow-up weighted-Mahalanobis classifier that exploits the
primary/secondary distinction, asymmetric missing-vs-spurious cost,
and a primary-cue coverage term also tops out at 50/59 — see
[`GEOMETRIC_CLASSIFIER.md`](GEOMETRIC_CLASSIFIER.md), which locates
the remaining ceiling in ontology design rather than scorer choice
and shows that the geometric method's T2 failures don't overlap with
structured LLM's, suggesting a disagreement-based ensemble signal.

## Limitations and Caveats

**Synthetic vectors only.** All 59 cases are constructed cue vectors,
not extracted from real video. Tier 2 simulates the noise structure of
a production extractor; this is a design choice, not a measurement.
The companion temporal-segmentation notebook tests realistic
boundaries; this experiment does not test against an annotated video
corpus.

**Author bias on Tier 3.** The ontology-adversarial cases were
designed by the same author who built the ontology. A more demanding
test would have a separate annotator construct adversarial vectors;
the cases here may systematically over- or under-represent the
ontology's actual blind spots.

**Single model, single prompt template.** Results are reported for one
LLM (Sonnet 4) with one prompt formulation. The size of the
baseline-vs-structured gap is robust to small prompt changes in
spot-checks but should not be assumed to transfer to other models or
substantially different prompt designs without re-evaluation.

**Tier 2 noise calibration is a design choice.** Beta(2, 2) reliability
is aggressive — a real production extractor likely sits between
Beta(2, 2) and Beta(5, 2). The 33% baseline on Tier 2 is a stress
result, not the expected production accuracy.

## Reproducing the Results

```bash
pip install -r requirements.txt
cp .env.example .env       # fill in ANTHROPIC_API_KEY
jupyter lab notebooks/01_cue_disambiguation_v2.ipynb
```

The v2 notebook executes 118 unique API calls (baseline + structured /
hold-out for each case), runs in 5–10 minutes on a cold cache, and
re-runs in seconds once `cache/` is populated. The v1 notebook is
fully separate and adds another ~108 calls.

All 59 case definitions, the literature profiles with citations, the
noise pipeline, and the ontology are checked in; the experiment is
fully deterministic given the same model and the same `.env`.
