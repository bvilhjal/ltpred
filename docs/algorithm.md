# Model and algorithms

This is the model reference. [Getting started](quickstart.md) chooses the analysis;
[Scoring](estimation.md) and [Fitting](inference.md) document the calls. Full
algorithm derivations and historical simulation tables live in the
[typeset methods report](#methods-report).

## The liability-threshold model

For a non-inbred individual, let full liability be the sum of additive genetic
liability and independent residual liability:

$$
\ell_i = a_i + e_i,\qquad
\operatorname{Var}(a_i)=h^2,\quad
\operatorname{Var}(e_i)=1-h^2,\quad
\operatorname{Var}(\ell_i)=1. \tag{1}
$$

The model is jointly Gaussian across relatives. A case exceeds the threshold
corresponding to population prevalence $K$:

$$
T=\Phi^{-1}(1-K). \tag{2}
$$

Here `h2` is liability-scale heritability. It is supplied to scoring; it is not
estimated as a side effect of constructing a score.

## The estimand

Let $D_F$ denote the observed family records encoded as liability bounds (or a
censoring mixture), $A$ the additive relationship matrix and $K(\cdot)$ the
cumulative-incidence model. LTpred targets

$$
\mu_i=\mathbb E[a_i\mid D_F,A,h^2,K(\cdot)]. \tag{3}
$$

The returned estimate approximates this model-defined posterior mean. It is
neither the realised generating value $a_i$, a SNP polygenic score, nor a disease
probability. Including the proband's diagnosis gives a quantitative phenotype
for a GWAS. For family-history prediction, leave that observation uninformative
and use only relatives' records available at the prediction landmark.

`LiabilityResult.var` is posterior genetic-liability variance;
`LiabilityResult.se` is Monte Carlo error in the estimated mean. PA has zero
Monte Carlo error but can have approximation error. More Gibbs draws can reduce
Monte Carlo error; they do not remove posterior uncertainty.

## Family covariance

`A` is twice kinship: parent–offspring and full-sibling entries are 0.5;
grandparent and half-sibling entries are 0.25. Role labels encode conventional
relationships; the pedigree route constructs `A` from parent links, including
inbreeding. Optional `C` and `M` kernels represent full-sibship and couple
shared environment. Before standardisation, write

$$
V=h^2A+c^2C+m^2M+(1-h^2-c^2-m^2)I. \tag{4}
$$

The component weights are nonnegative and sum to at most one. The kinship API
standardises each full liability using $s_j=\sqrt{V_{jj}}$, so its covariance
is $V_{jk}/(s_js_k)$ and equation (2) retains its prevalence meaning. The genetic
target is scaled by the same $s_i$. In the additive-only inbred case,

$$
\operatorname{Var}(a_i/s_i)=
\frac{h^2 A_{ii}}{1+h^2(A_{ii}-1)}. \tag{5}
$$

For non-inbred pedigrees without shared components, this reduces to equation (1).
`kinship_from_pedigree` returns `A`, not the standardised full-liability
covariance; `construct_covmat_from_kinship` performs that conversion.

### Adding environmental covariance to improve prediction

Shared environment changes which part of familial resemblance is attributed to
genetics. It can improve prediction of full liability while reducing the genetic
score. Supply `c2`/`m2` to single-trait role scoring; on the kinship route also
supply the aligned `c_kernel`/`m_kernel`. Additive relatedness alone cannot
identify whether two equally related people share a sibship or household.

The [scoring reference](estimation.md#shared-environment-components-c-and-m)
owns the kernel conventions and runnable examples.

### Pedigree selection and observation selection

The register driver extracts relatives within `max_degree` and retains the
ancestors required for exact kinship. Those extra ancestors are structural:
their diagnoses remain uninformative unless explicitly requested. In prediction
mode, censor follow-up at each relative's own age at the proband's calendar
landmark. A relative whose follow-up begins later contributes no phenotype.
The search then visits only people born before the landmark, so a later birth
cannot connect the proband to an earlier record.
See [data preparation](data-preparation.md#beyond-the-role-grammar-arbitrary-pedigrees)
for calendar alignment, unresolved parents and diagnostic counts.

## Connection to selection index and BLUP

For continuously observed full liabilities $\ell_F$, Gaussian conditioning gives

$$
\mathbb E[a_i\mid\ell_F]
=\operatorname{Cov}(a_i,\ell_F)\operatorname{Var}(\ell_F)^{-1}\ell_F. \tag{6}
$$

For interval observations, take the conditional expectation again:

$$
\mathbb E[a_i\mid D_F]
=\operatorname{Cov}(a_i,\ell_F)\operatorname{Var}(\ell_F)^{-1}
  \mathbb E[\ell_F\mid D_F]. \tag{7}
$$

The selection-index weights are unchanged; the phenotypes become truncated-normal
means. The resulting score is nonlinear in binary and censored observations.
Gibbs samples the truncated distribution; PA approximates its moments. Equations
(6)–(7) use a nonsingular observed covariance; redundant exact observations need
support-aware conditioning, which the PA implementation checks explicitly.

## Thresholds and observation models

Method names primarily describe the observations, not different genetic models.
Table 1 separates that choice from the inference engine.

**Table 1. Observation models under the liability-threshold framework.**

| Model | Observations |
|---|---|
| LT-FH | One population prevalence threshold; proband and/or relatives' binary statuses |
| LT-FH++ | Person-specific age/sex/cohort CIP bounds, with relatives |
| ADuLT | The same personalised bounds for the proband alone |
| Base PA-FGRS | Lifetime case intervals plus an age-censored-control mixture, evaluated with PA |

For LT-FH++/ADuLT, controls lie below their follow-up-age threshold. Cases are
pinned at their onset threshold by default (`case_mode="pin"`); the alternative
`"interval"` puts them above it. A missing observation is `(-inf, inf)`, not a
control. `thresholds_from_cip` accepts empirical CIPs; `age_thresholds` is a
logistic demonstration. [Data preparation](data-preparation.md#getting-lowerupper-from-status-and-age)
owns the recipes, and [CIP estimation](cip-estimation.md) distinguishes net from
competing-risk incidence.

### Base PA-FGRS: lifetime cases and censored controls

In the published base encoding, cases use $[\Phi^{-1}(1-K_{pop}),\infty)$.
Age-specific incidence enters the weights of the censored-control mixture,
using per-person `K_i` and `K_pop`. The convenience helpers `pa_thresholds` and
`thresholds_from_cip(case_mode="interval")` instead use onset-age case thresholds;
with the mixture, they define an age-dependent PA-FGRS-style variant. That variant
is neither base PA-FGRS nor the published PA-FGRS_ADT specification.
The mixture is available only with PA. It is also distinct from a
register-standardised family genetic risk score.

## Inference engine 1: Gibbs sampler

Gibbs samples one liability at a time from its conditional normal distribution
within the person's bounds. See [Geweke (1991)](https://rob-mcculloch.org/2019_cs/webpage/Geweke.pdf)
and [Kotecha and Djuric (1999)](https://doi.org/10.1109/ICASSP.1999.756335)
for the multivariate sampler and [Robert (1995)](https://doi.org/10.1007/BF00143942)
for truncated normal sampling. After burn-in, it averages retained draws and estimates
Monte Carlo error by batch means. The sampler covers single- and multi-trait
scoring, but not the PA-FGRS mixture. Seeds and retained-draw controls determine
reproducibility and precision; family streams remain independent when scoring
identical records or using chunked inputs.

The [scoring reference](estimation.md#choosing-gibbs-vs-pearsonaitken) owns sampler
controls and convergence diagnostics. Sampler convergence does not check the
prevalence, observation model or sampling design.

## Inference engine 2: Pearson–Aitken

PA processes truncated coordinates sequentially, updating the joint mean and
covariance with each coordinate's truncated moments. This is a deterministic
two-moment approximation that depends on processing order when several
intervals interact. Without a mixture, we condition exact pins jointly and
marginalise uninformative coordinates before the sequential updates. See the
[fold-order example](estimation.md#fold-order).

PA is the single-trait default. The restricted [nuclear-family quadrature](estimation.md#nuclear-family-quadrature)
route provides deterministic numerical integration for additive, non-inbred
nuclear families without shared-environment kernels or a mixture. Check its
refinement diagnostics.
[Numerical checks](validation.md) demonstrate agreement and its limits.

## Fitting the covariance (heritability)

Scoring conditions on covariance parameters. Fitting estimates them from
independent, non-overlapping families with common case/control thresholds and
identifying observed relationships. Supported sampling is population sampling or
inverse-probability weighting with known, strictly positive family inclusion
probabilities. A marginal case-rate guard can reject gross inconsistencies
under population sampling; under IPW it only warns, using an uncalibrated
heuristic. Passing either screen does not certify the sampling design.

`fit_heritability` and `fit_variance_components` use a stochastic moment fixed
point, not posterior sampling of the parameters. `fit_pairwise` and
`fit_pairwise_multi` maximise a composite likelihood from observed binary pair
patterns. Their family-cluster sandwich SEs are conditional on thresholds and
weights. The fit withholds SEs at a covariance boundary, with too few
independent families or with insufficient information (L5). The [fitting reference](inference.md)
owns model choice, uncertainty, ascertainment and replicated evidence links.

## Multiple traits

Multi-trait scoring uses Gibbs with vector `h2`, `genetic_corrmat` and
`full_corrmat`. The last is full-liability correlation, not residual correlation.
For covariance fitting, `fit_pairwise_multi` estimates trait heritabilities,
genetic and residual correlations and optional C/M covariance. Its `re` describes
residual E only. With C/M fitted, total non-genetic covariance also includes those
components; do not fold them into an A+E scorer. See the
[joint-fitting contract](inference.md#joint-heritability-and-cross-trait-correlations).
Unsupported alternatives remain in [research extensions](research.md).

## Algorithms in brief

Each algorithm is stated in full in the docstring of the module named with it;
Algorithms G, P and M carry the step names of the [methods report](#methods-report).
Steps are given as implemented.

**Algorithm G (Gibbs; `ltpred.gibbs`, `ltpred.estimate`).** With $Q=\Sigma^{-1}$,
coordinate $j$ is drawn from $N(\sum_{i\ne j}P_{ij}x_i,\ \mathrm{sd}_j^2)$ truncated
to its bounds, where $P_{ij}=-Q_{ij}/Q_{jj}$ and $\mathrm{sd}_j^2=1/Q_{jj}$.
**G1.** Group families by role set. **G2.** Integrate out each family's own
unbounded coordinates; the chain runs on the rest, $y$,
and the target contributes $\mathbb E[g\mid y]$ with posterior variance
$\operatorname{Var}(\mathbb E[g\mid y])+\operatorname{Var}(g\mid y)$. **G3.**
Hold pins and intervals narrower than $10^{-8}$ fixed. When only pins and
unobserved coordinates remain, compute the conditional moments directly.
Otherwise start free coordinates at their marginal truncated medians.
**G4.** Sweep by inverse CDF. Use the log-scale tail calculation for survival
probability below $2^{-1050}$ (about 38.03 standard deviations, reflecting the left
tail) or a nonfinite inverse.
When any free-coordinate variance conditional on pins is more than 16 times
its variance conditional on all other coordinates, also sweep along whitened
eigenvectors of the free precision block. Each joint move draws its scalar
displacement from the Gaussian conditional restricted by every original bound;
it preserves the same target law and holds pins fixed. **G5.**
After burn-in, stream sums, squares and batch means ($b=\max(\lfloor\sqrt{n}\rfloor,2)$);
store no draws. **G6.** Repeat rounds of fresh chains for unconverged families,
pooling sums, until every batch-means SE is at most `tol` or `max_rounds` is
reached (then warn). This is a Monte Carlo precision criterion, not a mixing
certificate. Batch means can miss slow exploration. With a fixed integer
seed, family seeds follow global row order. For fixed records, sampler
settings and covariance order, thread scheduling and chunk boundaries
leave Gibbs results bit-identical. The object API takes the covariance
order from the first family with the role set. Chunked PA agrees to rounding.

**Algorithm P (Pearson–Aitken; `ltpred.pearson_aitken`).** Selecting coordinate
$i$ from $N(m_i,v_i)$ to moments $(m^\star,v^\star)$ updates the others by
$m_j\leftarrow m_j+\Sigma_{ji}(m^\star-m_i)/v_i$ and
$\Sigma_{jk}\leftarrow\Sigma_{jk}+\Sigma_{ji}\Sigma_{ik}(v^\star-v_i)/v_i^2$.
**P1.** Put the target first (the object and role-array APIs sort the other roles
by name; kinship and direct `pa_algorithm`/`pa_estimate_batched` callers keep their own order).
**P2.** Drop absent non-target rows and condition
on all pins jointly, $m_X=\Sigma_{XP}\Sigma_{PP}^{-1}p$,
$V_X=\Sigma_{XX}-\Sigma_{XP}\Sigma_{PP}^{-1}\Sigma_{PX}$, sharing $V_X$ between
families with the same pins on a shared covariance. Incompatible pins raise.
**P3.** Fold the remaining intervals last to first with their truncated-normal
moments. **P4.** Apply the target's own interval. **P5.** Return its mean and
variance. The result is exact for pins plus at most one interval (the target's own
included) and otherwise a sequential two-moment approximation that can depend on
fold order. PA uses the serial kernel below 128 families in a kernel call
and can parallelise larger batches.

**Algorithm M (censored-control mixture; PA only).** A control observed below
its current-age threshold is a lifetime control or a not-yet-onset case. In P3
its moments are those of the two-component mixture split at the lifetime
threshold $T=\Phi^{-1}(1-K_{pop})$. Let $F$ be the current conditional normal
CDF and $L<T$ the lower bound. The weight on the lifetime-control component is

$$
\pi=\frac{C}{C+[1-F(T)](K_{pop}-K_i)/K_{pop}},
\qquad C=F(T)-F(L). \tag{8}
$$

The lower bound reduces only the lifetime-control mass. The finite upper
bound identifies a censored control. Applying it again would count censoring
twice. The factor $(K_{pop}-K_i)/K_{pop}$ assumes that onset timing among
eventual cases is independent of liability. Condition compatible exact pins
before projecting any intervals. If $L=-\infty$ and $K_i=0$, the observation
adds no information. At $K_i=K_{pop}$ only the lifetime-control interval remains.

**Algorithm Q (nuclear-family quadrature; `ltpred.quadrature`).** For an
additive, non-inbred nuclear family with unrelated parents and $h^2<1$, the
parental genetic values $z=(a_m,a_f)\sim N(0,h^2I)$ make all observed liabilities
conditionally independent. **Q1.** Use analytic shortcuts where they apply. **Q2.**
Condition $z$ on the pins exactly; with at most one interval left, return the
exact answer. **Q3.** Project onto the span of the interval rows' loadings (one or
two dimensions). **Q4.** Find the posterior mode by Newton's method with an
Armijo line search. **Q5.** Integrate on a Gauss–Hermite grid centred at the
mode: $\mathbb E[\mu(z)]$ and $\mathbb E[V(z)]+\operatorname{Var}[\mu(z)]$. **Q6.**
Double the nodes from 16 up to `quadrature_max_nodes` and accept when both of the
last two changes are within `quadrature_atol`; otherwise raise. The reported
error is a resolution change, not a certified bound.
[Armijo (1966)](https://msp.org/pjm/1966/16-1/pjm-v16-n1-p01-p.pdf),
[NIST DLMF §3.5(v)](https://dlmf.nist.gov/3.5.E28).

**Algorithm K (kinship; `ltpred.covariance`, `ltpred._selected_kinship`).** Over
a parents-first order, $A_{ii}=1+\tfrac12A_{s_id_i}$ and
$A_{ij}=\tfrac12(A_{s_ij}+A_{d_ij})$ for $i$ later than $j$; an unknown parent
contributes zero. The dense route fills one row per person. The selected route
evaluates only requested pairs and their dependencies with an explicit stack and a
bounded cache. Both routes use the same recurrence. Its values are dyadic
fractions, but a deep pedigree can require more than the 53 significant bits
of a float64. The routes then agree on a rounded value.

**Algorithm R (register driver; `ltpred.pipeline`).** **R1.** Validate the
inputs and each CIP once. **R2.** Build the parent graph and check it for cycles;
report unresolved parents. **R3.** For each proband, extract relatives within
`max_degree` plus the ancestors needed for exact kinship (closure-only); under
`use="prediction"` the search visits only people born before `index_time`.
**R4.** Form the observation set: closure-only rows are uninformative unless
`condition_closure`; under `use="prediction"` so is the proband's row, and each
relative is censored at their own age at the proband's `index_time`.
When `age_entry` indicates that follow-up starts later, keep that relative
in the pedigree with uninformative bounds. **R5.**
Convert records to pinned-onset bounds.
**R6.** When the positive-definiteness bound allows (smallest eigenvalue at
least $(1/h^2+3n(1+h^2)/(1-h^2))^{-1}>10^{-6}$ for $n$ members of the
extracted pedigree, including closure ancestors, as derived in the methods report), keep only the target and informative rows (exact
marginalisation) and compute their kinship by the dense or selected route of
Algorithm K; no repair is needed. Otherwise use and repair the full matrix. **R7.** Score
by PA (a family-free, non-inbred, unpinned proband uses the exact scalar ADuLT
moments instead). **R8.** Report
the per-proband observation counts and call-level diagnostics.

**Algorithm H (moment fit; `ltpred.fit`).** For
$\Sigma=\sum_c\theta_cK_c+(1-\sum\theta)I$: **H1.** Check non-overlapping IDs,
common thresholds and the case-rate screen. **H2.** Skip wholly unobserved
families. Check that the jointly observed pairs identify the components.
In a partially observed family, retain the unobserved members for Gibbs
augmentation and the weighted regression. **H3.** Initialise $\theta$ and the chains. **H4.**
Advance each family's latent-liability chain by `inner_sweeps` Gibbs sweeps.
**H5.** Update $\theta$ by the (weighted) Haseman–Elston regression of
$\ell_i\ell_j$ on the kernel entries. **H6.** Clip each component to $[\epsilon,1-\epsilon]$.
If their sum exceeds $1-\epsilon$, rescale them proportionally to that sum
limit before damping. **H7.** Report the mean after burn-in. The batch-means
`h2_se` describes Monte Carlo precision within this fit. Drift or long serial
dependence can make it too small even if the diagnostic gives no warning.
See [rare traits and sampling uncertainty](inference.md#fitting-heritability-from-the-family-data).

**Algorithm L (pairwise likelihood; `ltpred.pairwise`, `ltpred.pairwise_multi`).**
**L1.** Screen as in H1. **L2.** Tabulate jointly observed within-family pairs
into weighted $2\times2$ tables keyed by their kernel row. **L3.** Evaluate the
composite likelihood from bivariate-normal cell probabilities. **L4.** Maximise
under the non-negativity and residual constraints. Check the joint Newton
step using the full Hessian. If this step cannot leave a boundary
feasibly, refine along it. Check the constrained score at the returned point.
**L5.** Report the family-cluster sandwich $H^{-1}JH^{-1}$, only for interior
fits with more families than parameters, a positive-definite Hessian and
full-rank centred score covariance. Withhold SEs if these checks fail or the
resulting covariance is invalid. The multi-trait fit parametrises $\Sigma=G\otimes A+S\otimes C+T\otimes M+E\otimes I$
with PSD components and unit total variance per trait, and derives $h^2$, $r_g$,
$r_e$ and their SEs by the delta method.

## Methods report

The detailed derivation is in the
[methods PDF](https://github.com/bvilhjal/ltpred/blob/main/report/ltpred_methods.pdf).
The [report README](https://github.com/bvilhjal/ltpred/blob/main/report/README.md)
gives its version, sources and rebuild instructions. Find dated measurements
and their provenance in the
[benchmark ledger](https://github.com/bvilhjal/ltpred/blob/main/benchmarks/RESULTS.md).

Method citations are collected in
[CITATION.cff](https://github.com/bvilhjal/ltpred/blob/main/CITATION.cff) and the
report. [Assumptions](assumptions.md) provides the real-data checklist.
