# Chemistry-local ASO neurotoxicity ranker

## Scope and contract

`solver.fit(records, rng)` learns only from its argument. `solver.score(...)`
returns one finite, molecule-local number, higher meaning more toxic. No target
identity is inferred or used. The prediction program reads no measurements or
trained assets from disk, makes no network calls, and uses no scoring-batch
statistics. Descriptor caches contain no labels or fitted coefficients.

This predicts an injury ordering, not knockdown, a calibrated probability, or a
clinical safety threshold. Component contributions are associations, not proof
of causal pathways.

## Molecular components retained

- **Backbone and sugar:** PS content, placement and runs; gap/wing sizes;
  asymmetry; sugar counts. PS is a candidate driver of protein avidity.
- **PS/base presentation:** bases adjacent to sulfur-bearing linkages, including
  wing contacts.
- **Immune-relevant motifs:** methylated versus unmethylated CpG and short motifs.
- **Regional recognition:** DNA-core versus modified-wing mono-/dinucleotides,
  coarse regional polarity and local single-base placement.
- **Local patches:** composition-adjusted 3-, 5-, and 7-base patch enrichment,
  including PS-weighted patches. Regional motifs never join disconnected wings.
- **Core/wing context:** nine products between regional purine, GC and keto
  composition contrasts (`regional_cooperativity.py`).
- **Boundary-relative dinucleotides:** oriented dimers in the two wings and
  three gap contexts (`recognition_context.py`).
- **Fold-sequestered bases:** ensemble paired-probability-weighted regional base
  counts (`conformational_exposure.py`). This is an RNA-fold proxy, not a full
  modified-DNA conformational model. Missing/malformed folds give zero correction;
  toolkit availability is not itself predictive.

## New component: additive molecular response curves

### Motivation

A linear PS or motif coefficient assumes each additional linkage or motif has
an identical association with injury. Protein avidity, motif recognition and
base sequestration need not have linear responses. The new module permits
threshold-like and saturating associations without fitting unrestricted
interactions across hundreds of positional indicators.

`additive_response.py` learns a generalized additive response model on the
existing chemistry, immune, PS/base, regional mono-/dinucleotide, core/wing
context and fold-sequestration descriptors. It excludes fine positional,
patch and boundary-relative dimer features from this correction. There are no
new toolkit calls or invented sequences.

### Fitting and inspection

The response model starts at the training mean toxicity and fits at most 120
small residual corrections. Each correction tests **one named property at one
threshold**. Exact splits between observed descriptor values are selected by
squared-error gain with ridge-shrunk leaf values:

```
minimum records on either side = max(10, floor(0.025 * n))
leaf update = 0.04 * sum(residual on that side) / (side count + 10)
```

A split is rejected if it does not improve the regularized objective over an
unsplit leaf. Fewer than 20 training records, constant descriptors, or constant
responses produce a constant response component. Support counts refer to rows,
not independent molecules; related sequence walks remain correlated.

The result is an explicit sum of one-property step functions. Learned feature
indices, thresholds and leaf contributions are stored in the fitted state.
`additive_response.contributions(...)` exposes every threshold's contribution.
The use of one-property updates does not make a descriptor mechanistically
independent: for example, the existing core/wing composition product is already
an explicit two-region descriptor.

### Combining with the existing model

The existing two ridge views, descriptor amplitudes and sample-aware ridge
penalties are unchanged. Their combined affine prediction remains the primary
component. The response curves provide a bounded alternative estimate in the
same measured-severity units:

```
p = number of main-effect descriptors, excluding patch/cooperative/context blocks
n = number of finite-response fitting rows
w = 0.1 + 0.4 * p / (n + p)
score = (1 - w) * linear_score + w * additive_response_score
```

The lower-capacity response curves receive more weight when rows per linear
descriptor are scarce. This smooth complexity ratio is recomputed on every
fit; it has no branch on a particular sample count. Both model components learn
only from `fit` arguments and neither uses group identity. No prediction is
normalized, ranked, or rescaled using the scoring batch.

`solver.explain(...)` reports the weighted linear blocks and separate
`response_curve_*` blocks by molecular mechanism. Together with the baseline,
these sum to the prediction. Correlated descriptors can share credit, and
neither a fitted threshold nor a contribution establishes a biological cause.

## Development evidence

Run `python validate_solver.py` with `$TOX_POOL_FIT` set. Its reference now
reconstructs the **immediate incoming solver**, including boundary-relative
dimers, fold corrections and sample-aware ridge penalties. Only the additive
response component and blend are new in the comparison.

The fit pool contains 1,536 records across six unequal-sized targets. Every
comparison holds out an entire target. Reduced training shares use twelve
sampling seeds (71–82), giving 72 instances per share; the full-share comparison
has six. The reported objective is the median of **instance correlations**,
not a median of group-averaged correlations.

| Fit share | Incoming median | Revised median | Incoming mean | Revised mean |
| --- | ---: | ---: | ---: | ---: |
| 100% | 0.7034 | **0.7062** | 0.6255 | 0.6257 |
| 60% | **0.6958** | 0.6942 | **0.6213** | 0.6209 |
| 30% | 0.6690 | **0.6725** | 0.5921 | **0.5979** |
| 10% | 0.5967 | **0.6148** | 0.5264 | **0.5462** |
| 3% | 0.4573 | **0.4954** | 0.4333 | **0.4503** |

Full-share per-target correlations, in opaque fit-pool group order:

| Group | Records | Incoming | Revised |
| --- | ---: | ---: | ---: |
| 0 | 357 | 0.706 | 0.706 |
| 1 | 26 | 0.701 | 0.707 |
| 2 | 340 | 0.737 | 0.742 |
| 3 | 29 | 0.393 | 0.382 |
| 4 | 223 | 0.505 | 0.507 |
| 5 | 561 | 0.711 | 0.711 |

The small full-share loss on group 3 and the loss at 60% share are real.
These are development targets used to choose the change, not unseen validation
genes or graded instances. Only six targets provide weak evidence of transfer;
these results are not an unbiased estimate of external performance.

Exploratory comparisons of additional energy/enzyme terms, trinucleotides,
avidity/composition powers, robust/within-target fitting and deeper trees did
not provide a compelling reason to replace the molecular linear model.
One-property response curves were retained as a small, inspectable complement,
principally for their lower-data behavior. The off-target lookup returned no
hits dictionaries for **any** record in this local fit pool, so no fitted
off-target effect is claimed or included. This is missing information, not
biological evidence of zero off-target burden.

## Checks and runtime

The harness tests exact subset/reversal invariance, finite outputs for missing
chemistry and empty/single-record/unfitted states, invalid-label filtering,
group-label independence, deterministic fits, independence of fitted states,
chemistry sensitivity, and explanation sums. Existing descriptor and mocked
fold tests remain in place.

New response-model checks cover deterministic thresholds/coefficients,
excluded-feature independence, additive intervention effects, minimum split
support, contribution sums, and constant/small-sample degeneracies. All checks
passed. Locally a cached full-pool fit took about 0.31 seconds; scoring plus
subset/reversal/explanation checks took about 0.18 seconds. The complete
multi-share harness took about 39 seconds.

## Remaining limitations

The model does not identify proteins or innate immune sensors, resolve PS
stereochemistry, model exposure kinetics, or directly estimate transcriptome
hybridization-dependent injury. The folding proxy and learned response curves
are imperfect approximations. Chemistry diversity is limited, chiefly MOE/DNA
gapmers. Unknown chemistry is not evidence of safety, and favorable rankings
still require experimental validation.
