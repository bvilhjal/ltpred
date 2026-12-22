# Fitting model parameters

Fit liability-scale heritability, genetic/residual correlations and
shared-environment covariance from family data. If those parameters are already
available, go to [Scoring](estimation.md). Unsupported prototypes stay in
[research extensions](research.md).

!!! danger "Supported sampling contract"

    All four fitters assume **independent, non-overlapping families** and common
    case/control thresholds. When `pid` is supplied, a person appearing in more
    than one family raises. Use `estimate_liability` for overlapping register
    pedigrees.

    Use `sampling="population"` for an unascertained sample. For selection on
    observed status, use `sampling="ipw"` with one reciprocal **known, strictly
    positive** inclusion probability per family. Omitting `sampling` warns and
    assumes population sampling. No weight can reconstruct a stratum with zero
    inclusion probability, and `bootstrap_fit` does not repair selection bias.

    Under population sampling, each role and trait with at least 30 observed
    families is screened for gross inconsistency with the threshold's
    prevalence. The screen requires a case-rate ratio outside
    `[1/1.15, 1.15]` and an exact binomial tail in the observed direction of
    at most 9.87e-10. At K = 0.05 it flags enrichment from 1.76× at N = 1,500
    and 1.274× at N = 10,000. A mismatch can mean ascertainment **or the wrong
    prevalence**. The benchmark shows 1.51× enrichment already inflates h²
    by +0.48.

    Under IPW, a large weighted mismatch only warns. Its trigger uses Kish
    effective sample size as an uncalibrated heuristic, not a binomial test:
    outcome-dependent weights change the sampling variance. Sampled weights
    alone cannot establish that a design is invalid or a stratum has zero
    inclusion probability.

The meaning of `se` differs by method. Haseman–Elston (HE) fits report a
within-dataset Monte-Carlo diagnostic, not sampling uncertainty. Pairwise fits
report conditional, asymptotic family-cluster sampling SEs for identifiable
interior estimates. `bootstrap_fit` provides approximate family-cluster
uncertainty when its design assumptions hold.

## Choose a fitter

**Table 1. Fitters for independent families with common binary thresholds.**

| fitter | use when | computation and uncertainty |
|---|---|---|
| `fit_heritability` | additive h² only | stochastic moment fixed point; family bootstrap |
| `fit_variance_components` | separate A, C and/or M with identifying relationships | stochastic moment fixed point; family bootstrap |
| `fit_pairwise` | deterministic single-trait A/C/M | composite likelihood; interior cluster-sandwich SEs |
| `fit_pairwise_multi` | joint trait h², genetic/residual correlations, optional C/M | multivariate composite likelihood; interior cluster/delta-method SEs |

Identification requires jointly observed relationship contrasts. Reserve
personalised CIP or onset bounds for scoring. Each HE iteration revisits
the families. Pairwise fits tabulate observed pairs once before optimising.
The [benchmark ledger](https://github.com/bvilhjal/ltpred/blob/main/benchmarks/RESULTS.md)
gives the designs used to assess recovery and cost.

## Fitting heritability from the family data

`fit_heritability` alternates Gibbs augmentation of latent liabilities with a
damped Haseman–Elston update. We regress liability cross-products on the
pair's relationship coefficients. Both HE fitters impute liabilities for
unobserved members of partially observed families and warn. If mothers
are more often recorded for affected children, dropping the missing pairs
would overrepresent affected children. Conversely, adding an unobserved
mother to a singleton changes the HE update. Keep the actual family
structure. Use `fit_pairwise` to count only jointly observed pairs when
the observation design supports that analysis.
[Haseman and Elston (1972)](https://doi.org/10.1007/BF01066731),
[Elston et al. (2000)](https://pubmed.ncbi.nlm.nih.gov/10861893/).

The post-burn-in trace estimates a stochastic-approximation fixed point.

```python
from ltpred import fit_heritability
fit = fit_heritability(fitting_families, sampling="population")
fit.h2, fit.h2_se       # estimate and within-fit MC diagnostic
```

**For rare traits, prefer `fit_pairwise`.** At prevalence 0.01 the default
HE run can still depend on its starting value after 1,500 updates
or settle near a boundary far from the generating value. Both HE
fitters warn at an assumed case or control frequency of 1% or less.
This precaution does not establish a safe prevalence cutoff.

In [one simulated cohort](https://github.com/bvilhjal/ltpred/blob/main/benchmarks/RESULTS.md#5-heritability-fitting-bench_fit_heritabilitypy)
of 3,000 families at 1% prevalence, the generating h² was 0.20. Changing
only the fit seed gave a mean of 0.963 over 25 HE fits. Their SD was
0.026, three times the root mean square of `fit.h2_se`. The pairwise
estimate on the same families was 0.233 (family-clustered SE 0.163).
This last SE describes sampling uncertainty. Varying the seed measures
only computational variability and cannot establish average bias across cohorts.

Repeat this check with `python benchmarks/bench_fit_heritability.py --fixed-cohort`.
For sampling uncertainty, resample independent families after checking
that the estimator is stable.

Both HE fitters estimate Monte Carlo error from successive batch means.
With at least ten complete batches, they warn if the lag-one sample
autocorrelation of those means exceeds 0.6 or the first and last quarters
differ by more than four nominal SEs of the difference. We compute those
SEs assuming independent batches. These checks are descriptive and apply
to the full-data fit only. Compare longer runs, increase `burn_in`, change
`seed` and, for `fit_heritability`, vary `h2_init` before using the fit.

### Family-cluster uncertainty: `bootstrap_fit`

```python
from ltpred import bootstrap_fit
bs = bootstrap_fit(
    families,
    lambda f: fit_heritability(f, seed=1, sampling="population").h2,
    n_boot=100,
)
bs.estimate, bs.se, (bs.ci_low, bs.ci_high)
```

The callback can return any scalar or array from a fitter. Fix its internal
seed so spread reflects family resampling rather than sampler noise. For IPW,
pass `weights=weights` and use a two-argument callback such as
`lambda f, w: fit_heritability(f, sampling="ipw", weights=w, seed=1).h2`;
families and weights are resampled by the same indices.

Cost is `n_boot + 1` fits. The case-rate screen runs on the full-data fit
only; a resample redraws the same cohort, so its rates scatter around the
cohort's own and are not screened again. The interval assumes independent
clusters and a valid sampling design; zero-probability strata, overlapping pedigrees and
boundary parameters need separate treatment. Increase `n_boot` until the SE
and percentile endpoints are stable and report the value used.

## Deterministic pairwise fitting

`fit_pairwise` estimates the same A/C/M fractions by maximising a composite
likelihood of binary relative-pair probabilities. We compute those
probabilities by integrating the bivariate normal density at the two
thresholds with respect to the correlation.
[Lindsay (1988)](https://doi.org/10.1090/conm/080/999014),
[Plackett (1954)](https://doi.org/10.1093/biomet/41.3-4.351).

```python
from ltpred import fit_pairwise
pw = fit_pairwise(fitting_families, components=("A", "C"), sampling="population")
pw.components, pw.residual
pw.se, pw.inference_status
```

Components need independent identifying contrasts among **observed** pairs.
Fractions are nonnegative and sum to at most `1 - eps` (`1e-6` by default).
For one component and one relationship contrast, the likelihood score
determines the appropriate endpoint or brackets an interior solution.
Other fits scale the objective and component steps by local likelihood
sensitivity. A sibling pair informs the sum `A/2 + C`. Even a very large
sibling sample can leave the separate components poorly determined if
few other relationships are observed. Both pairwise fitters check the
joint Newton step where curvature is positive. A feasible step can
leave a boundary. Otherwise the fitters refine along the boundary.
This improves the numerical optimum. It cannot narrow the sampling
uncertainty from a weak contrast. The joint trait fitter can retry a
failed projected score check within the original iteration budget.
Failed, infeasible or nonstationary optimization raises. IPW weights are
normalised to mean one; the weighted marginal screen does not prove joint
positivity or weight correctness.

For an interior fit, `pw.covariance` follows `pw.component_order` and `pw.se`
is its diagonal SD. The sandwich aggregates pair scores within each family
before estimating score variation. This accounts for dependence among pairs
within a family. The SE is asymptotic and conditional on supplied thresholds
and weights. [Varin, Reid and Firth (2011)](https://www3.stat.sinica.edu.tw/statistica/oldpdf/A21n11.pdf).

At a component/residual boundary (within `max(1e-7, 10*tol)`),
`at_boundary` is true and covariance/SEs are `NaN`; `inference_status` also
distinguishes insufficient clusters or information. Ordinary normal intervals
and likelihood-ratio tests are then inappropriate. Bootstrap/profile inference
at a boundary needs its own calibration.

## Joint heritability and cross-trait correlations

```python
from ltpred import fit_pairwise_multi
joint = fit_pairwise_multi(
    two_trait_families, components=("A", "C", "M"), sampling="population")
joint.h2, joint.rg, joint.re
joint.se["h2"], joint.se["rg"], joint.se["re"]
joint.components["C"], joint.correlations["C"]
joint.inference_status
```

Each member needs one bound per trait. Thresholds may differ between traits
but must be common across people within each trait. Missing phenotypes use
`(-inf, inf)`; see the [input recipe](data-preparation.md#preparing-multiple-traits-for-covariance-fitting).

With phenotype-major coordinates, the fitted model is

\[
\Sigma = G\otimes A + S\otimes C + T\otimes M + E\otimes I,
\qquad \operatorname{diag}(G+S+T+E)=1. \tag{1}
\]

`components=("A",)` omits S and T. Every component is PSD and residual E has
eigenvalues at least `eps`. C means full-sibship environment; M describes
spousal resemblance, not the inheritance consequences of assortative mating.
As in `fit_pairwise`, the objective and parameter steps are scaled by local
likelihood sensitivity. The final check measures the feasible score step
in covariance units. If a sparse fit fails that check, the fitter raises
`RuntimeError`. A component on the boundary has no ordinary normal SE.

`h2 = diag(G)`, `rg` standardises G and **`re` standardises residual E**.
Shared-environment correlations are separate in `correlations["C"]` and
`correlations["M"]`. `rp` sums all components, so `rp - genetic_cov` is total
non-genetic covariance and differs from `env_cov` when C/M is present. These
are model decompositions, not causal effects.

Only jointly observed coordinates contribute. Missingness must preserve pair
distributions; imputing a completely missing relative creates no identifying
contrast. We propagate the family-cluster sandwich covariance to correlations
by the delta method, conditional on thresholds and weights.
[Oehlert (1992)](https://doi.org/10.1080/00031305.1992.10475842).

`parameter_order` indexes free covariance entries and
`parameter_covariance` their joint uncertainty. A
boundary in any component withholds all normal SEs; the tolerance is
`max(1e-7, 10*sqrt(tol))`. A correlation is `NaN` if either component
variance is at or below this tolerance.

Even at an interior fit, normal intervals for `rg` can miss the asymmetry
of the ratio when either heritability is small relative to its SE. In 180
simulations of 3,000 families (parents and two children, both prevalences
0.10, h² = 0.01 and 0.60, genetic correlation −0.999, residual correlation
0.10), 100 fits withheld SEs. Only 50 of the 80 nominal 95% intervals
covered the genetic correlation. Check coverage in simulations matching
the intended design.

`benchmarks/bench_pairwise_multi.py` covers both correlation signs and nulls,
A+C+M, MCAR, IPW and omitted shared environment. Its evidence is limited to
the tested designs. Multi-trait scoring is A+E, so do not pass a C/M fit's `rp`
as `full_corrmat`: that would incorrectly treat shared covariance as residual E.

## Ascertained samples

**Table 2. HE estimates under proband ascertainment.** The simulation
(`bench_ascertainment.py`) used 2,000 nuclear families, true h² = 0.5,
K = 0.05 and two replicates.

| realised case share ÷ assumed K | 0.95× | 1.51× | 1.96× | ≥ 2× |
|---|---:|---:|---:|---:|
| fitted `h²` | 0.420 | 0.984 | 0.998 | 1.000 |

This is bias, not just noise: the proband-ascertained arm remains at +0.500
bias from N = 1,000 to 10,000 and across initial values. See
[RESULTS §29](https://github.com/bvilhjal/ltpred/blob/main/benchmarks/RESULTS.md#29-ascertainment-what-the-fitters-do-on-selected-samples-bench_ascertainmentpy).

### When you can correct it: `sampling="ipw"`

For a known design with positive inclusion probability `π` in every stratum,
pass `weights = 1 / π`.
[Horvitz and Thompson (1952)](https://doi.org/10.1080/01621459.1952.10483446).

```python
import numpy as np
from ltpred import fit_heritability

# 50/50 case/control cohort from population prevalence K = 0.05:
keep_p = 0.05 * 0.5 / (0.5 * 0.95)
weights = np.where(proband_is_case, 1.0, 1.0 / keep_p)
fit = fit_heritability(families, sampling="ipw", weights=weights)
```

Augmentation within a given family is already conditional on its statuses;
selection breaks the **mix** of families, which the weights restore. In the
benchmark this returns case-enriched fits from the boundary to near the true
0.5.

Two limits remain:

- **Positivity.** No finite weight reconstructs a stratum with zero inclusion probability.
  Ascertainment through an affected proband is the standard failure. Weighted
  marginal case rates provide a diagnostic warning; they cannot establish
  invalid weights or joint positivity.
- **Efficiency.** At K = 0.05 a 50/50 cohort needs weights up to 19×, greatly
  reducing effective sample size. IPW buys accuracy with precision.

ltpred cannot infer weights from the data. Family-history selection is
correctable only when every complete observed family pattern has a known,
strictly positive inclusion probability.

!!! warning "A scale correction is not a selection model"

    A Lee observed→liability factor depends only on `(K, P)` and cannot repair
    these fits: at fixed K, true h² = 0 and 0.5 can both return 1.000, so no
    invertible constant maps both back. The fitters already estimate on the
    liability scale. Use `observed_to_liability_h2` only to convert an
    observed-scale estimate from another method.

## Sensitivity to the assumed heritability

```python
import numpy as np
from ltpred import estimate_liability
grid = [0.3, 0.4, 0.5, 0.6, 0.7]
scores = [estimate_liability(families, h2=h).est["genetic"] for h in grid]
min_corr = np.corrcoef(scores)[np.triu_indices(len(grid), 1)].min()
```

In the calibration benchmark, varying assumed h² from 0.2 to 0.8 barely
changed the correlation with true genetic liability (0.429–0.431), while
the calibration slope fell from 2.24 to 0.68. Some pairs of people can
still change rank. If ranking determines selection, compare who crosses
the intended cutoff. To assess sensitivity to the prevalence or incidence
curve, rebuild the bounds and repeat the comparison.

## Variance components (A / C / M)

```python
from ltpred import fit_variance_components
vc = fit_variance_components(families, ("A", "C"), sampling="population")
vc.components["A"], vc.components["C"], vc.residual
```

C is identified only by full-sib pairs. `vc.se` has the same Monte-Carlo-only
meaning as `h2_se`; use `bootstrap_fit` for sampling uncertainty. With
`("A",)` the result matches `fit_heritability`.

M loads on genetically unrelated mate pairs (parents and grandparent couples).
It describes spousal resemblance from shared adult environment and/or
assortative mating but is not a generative assortative-mating model. Because
mates have A = 0, omitting M usually biases A much less than omitting C.
Every identifying pair set must be present. Dominance is unsupported because
the role bank provides no independent dominance kernel. C and M kernels are
PSD equivalence-class partitions with unit diagonal; residual variance is
`1 - sum(components)`, floored at `eps`.

## Unsupported research prototypes

HE multi-trait genetic-correlation and onset-age-decay fitting, common-factor
and genetic-nurture models, MCEM and parametric-bootstrap tests live in
[`research/advanced_fitting.py`](https://github.com/bvilhjal/ltpred/blob/main/research/advanced_fitting.py).
They are available only from a source checkout and are not part of the
supported distribution. See [research extensions](research.md).
