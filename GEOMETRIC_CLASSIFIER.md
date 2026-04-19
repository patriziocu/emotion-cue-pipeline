# Geometric Classifier — Weighted Mahalanobis Over the Cue Ontology

A short writeup of a second simple baseline for cue disambiguation:
a weighted Mahalanobis-family classifier that sits between the cosine
classifier in `src/ontology.py` and the structured LLM path, and uses
the same ontology primary/secondary cue lists more aggressively than
cosine does. The full experiment is in
[`notebooks/03_geometric_classifier.ipynb`](notebooks/03_geometric_classifier.ipynb);
this document is the reading guide.

## Motivation

The v2 cosine classifier landed at 50/59 (85%), ahead of structured
LLM at 44/59 (75%) — see
[`CUE_DISAMBIGUATION.md § Simple baseline comparison`](CUE_DISAMBIGUATION.md#simple-baseline-comparison).
Cosine treats every cue as equally informative and every deviation from
the prototype as equally costly. Both assumptions are clearly wrong
against the ontology we already have: primary cues carry more
diagnostic weight than secondary or background cues, and missing a
primary cue is very different from picking up a mild false positive.
The question this notebook asks is whether **exploiting more of the
ontology's structural information with a purely geometric method**
closes the remaining gap to ceiling, or reveals that the gap is about
the ontology itself rather than the scoring metric.

## The Scorer

Both cosine and geometric score against the same signal prototype
`mu_s` built by `build_signal_profile` (primary = 0.75, secondary =
0.40, other = 0.10). The geometric scorer adds three knobs:

```
    S(x, s) = coverage(x, s)^gamma * exp(-0.5 * d^2(x, mu_s))

    d^2(x, mu_s) = sum_i w_i(x_i, mu_i, s) * lambda_i(s) * (x_hat_i - mu_hat_i,s)^2

    w_i      = beta     if x_hat_i <  mu_hat_i,s   (missing)
             = alpha    if x_hat_i >= mu_hat_i,s   (spurious / over)

    lambda_i = lambda_primary   (for primary cues)
             = lambda_secondary (for secondary cues)
             = lambda_other     (otherwise)

    x_hat    = x / ||x||_2
    mu_hat   = mu / ||mu||_2

    coverage(x, s) = mean(x_i > tau  for i in primary(s))
```

L2-normalising both `x` and `mu` is what makes the degenerate case
`gamma=0, alpha=beta=1, lambda=1` argmax-equivalent to the cosine
classifier, since `||x_hat - mu_hat||^2 = 2 - 2 cos(x, mu)`.
Coverage is computed on the raw (un-normalised) `x` because `tau` is
an absolute activation threshold, not a direction. The code lives in
[`src/geometric.py`](src/geometric.py); no training, no LLM calls, no
parameter fitting.

Four named ablations isolate what each knob contributes:

| Ablation | gamma | alpha | beta | lambda (P/S/O) | Meaning |
|---|---|---|---|---|---|
| A0 | 0 | 1 | 1 | 1 / 1 / 1 | Cosine-equivalent sanity check |
| A1 | 0 | 1 | 1 | 4 / 1 / 0.25 | + precision weighting |
| A2 | 0 | 0.5 | 2.0 | 4 / 1 / 0.25 | + asymmetric cost |
| A3 | 1.0 | 0.5 | 2.0 | 4 / 1 / 0.25 | + primary-cue coverage (full proposal) |

## Results

Per-tier accuracy on the same 59-case v2 test set:

| Method | T1 (n=12) | T2 (n=24) | T3 (n=11) | T4 (n=12) | Total |
|---|---|---|---|---|---|
| Baseline LLM    | 10/12 (83%) | 8/24 (33%)  | 8/11 (73%)  | 10/12 (83%) | 36/59 (61%) |
| Structured LLM  | 12/12 (100%) | 11/24 (46%) | 10/11 (91%) | 11/12 (92%) | 44/59 (75%) |
| Cosine          | 12/12 (100%) | 16/24 (67%) | 10/11 (91%) | 12/12 (100%) | **50/59 (85%)** |
| A0 (cosine-eq)  | 12/12 (100%) | 16/24 (67%) | 10/11 (91%) | 12/12 (100%) | **50/59 (85%)** |
| A1 (precision)  | 12/12 (100%) | 16/24 (67%) | 9/11 (82%) | 12/12 (100%) | 49/59 (83%) |
| A2 (+asymmetry) | 12/12 (100%) | 15/24 (63%) | 9/11 (82%) | 12/12 (100%) | 48/59 (81%) |
| A3 (+coverage)  | 12/12 (100%) | **17/24 (71%)** | 9/11 (82%) | 12/12 (100%) | **50/59 (85%)** |

A0 matches cosine per-case (0 disagreements), which is the
sanity-check acceptance criterion. γ sensitivity on the A3 axis is a
flat-topped curve between γ=0.5 and γ=1.0 (both 50/59); γ=1.5 and
γ=2.0 fall back to 49/59 and 48/59. (α, β) sensitivity is similar —
symmetric (1, 1) drops to 47/59, but (0.5, 2.0) and (0.3, 3.0) are
indistinguishable at 50/59. See
[`figures/nb3_02_gamma_sensitivity.png`](figures/nb3_02_gamma_sensitivity.png)
and
[`figures/nb3_03_alphabeta_sensitivity.png`](figures/nb3_03_alphabeta_sensitivity.png).

## Interpretation

**Aggregate accuracy is bounded by the prototype, not the scorer.**
Cosine, A0, and A3 all land at 50/59. A1 and A2 actively regress.
T1 and T4 are at ceiling for every method (both built from the
AU-to-cue dictionary the ontology itself derives primaries from, so
the vectors sit in the ontology's native geometry); T3 loses the same
blended case for every structured variant. **Only T2 (production
noise) separates the methods.**

**Coverage is the one knob that pays off.** A3 recovers one T2 case
that A2 misses (case 18, boredom with a spurious `nose_wrinkle`
activation). Precision and asymmetry on their own slightly hurt,
because the v2 noise model systematically raises engagement's three
primary cues (`gaze_fixation`, `lean_forward`, `open_palms` — generic
approach markers) above τ even on cases whose true signal is e.g. anger
or disgust. The coverage term in A3 gates those through by requiring
that **most** of a signal's primaries clear τ, not just that the
surviving cues are well-weighted.

**The geometric method's failures don't overlap with the LLM's.** The
two T2 cases where structured LLM regressed vs baseline LLM (case 18
boredom, case 19 confusion) are both classified correctly by A3.
Conversely, A3 loses seven T2 cases that are either correct under
cosine or correct nowhere — most of them due to engagement over-firing.
**An ensemble that reported low confidence when A3 and structured LLM
disagree would have a principled abstain signal** that neither method
gives individually.

## Limitations

- **n = 59 is too few to resolve per-tier effects reliably.** A one-case
  flip on T2 is 4 pp of accuracy; under a binomial null the observed
  cosine → A3 T2 improvement (16 → 17) is well inside noise. Read the
  A3 number as a direction, not a result.
- **The v2 set overweights the ontology's native geometry.** T1, T3,
  and T4 are built from the same AU-to-cue dictionary the ontology
  uses. Both cosine and the geometric method inherit that alignment.
  A stronger test would include cue vectors constructed from video by a
  real extractor.
- **The hyperparameters were not fit.** Named ablations are defensible
  defaults (λ ratios from psycholinguistic precision-weighting work,
  β > α from prospect-theory loss-aversion), not optima. A grid search
  on the v2 set would inflate the headline number without justifying
  generalisation.
- **No mixture prototypes.** Each signal has one prototype in this
  scorer. Blended-emotion cases (T3 stage-fright, sheepish joy) would
  benefit from a mixture model, which would also change the
  interpretation of coverage. Out of scope here.

## Related Work

The scorer is a diagonal Mahalanobis distance over an L2-normalised
prototype — standard in prototype networks (Snell et al., *NeurIPS*
2017) and Gaussian nearest-mean classifiers. The primary-cue coverage
term is a soft version of attribute-based classification from
zero-shot learning (Lampert et al., *CVPR* 2009), where predicting a
class requires most of its defining attributes to fire.

## Next Step

The ontology is the bottleneck, not the metric. The most leveraged
experiment is **shrinking engagement's primary cue list** from
`{gaze_fixation, lean_forward, open_palms}` (all approach-generic) to
a discriminative subset that doesn't fire on generically-arousing
negative emotions. Second priority is **adding anti-cues** (signals
whose activation should *subtract* evidence for a candidate). Both
changes are local ontology edits and would re-run against this
notebook as a regression check in minutes.
