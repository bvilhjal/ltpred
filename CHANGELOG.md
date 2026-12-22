# Changelog

All notable changes to ltpred are recorded here. This project follows
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); while the major
version is 0 the public API may still change between minor releases.

Entries list user-visible behaviour: API changes, changed numbers, fixed defects
and measured performance. Documentation-only corrections, benchmark
housekeeping and the review findings behind each change are summarised, not
itemised; the full per-release notes up to v0.7.4 are in git history
(`git show dc5336c:CHANGELOG.md`), and review findings are indexed in
[the review ledger](docs/MAINTAINING.md).

## Unreleased

## 0.8.6 — 2026-12-22

- Prediction handles rounding at entry, diagnosis and follow-up dates
  consistently, accepts numeric times or `datetime64[D]` dates with ages
  in days, and rejects missing dates. Relatives have a reproducible order
  even when numeric and text IDs print alike.
- HE fitting warns when unobserved relatives enter the regression through
  imputation. Its rank check is independent of the overall weight scale.
  Pairwise fits check weak combinations of components and can move away
  from a spurious boundary before reporting estimates and uncertainty.
- Multi-trait outputs follow the supplied label order. Two-trait simulations
  validate labels, retain their own prevalences and report undefined residual
  correlations as NaN. Register simulation warns on wholly unmatched parents.
- PA checks exact pin identities and lifetime control support. Quadrature
  preserves the variance of a narrow full-liability observation. Gibbs rejects
  masked covariances and drops unused posterior variances when streaming.
  Age threshold helpers reject curve parameters that expand the cohort.
- Clarified incidence grids, competing events, seeded reproducibility and
  cross-fitted benchmark interpretation. Consolidated the benchmark index.

## 0.8.5 — 2026-12-20

- Pearson–Aitken now conditions on exact onsets before folding intervals
  when the censoring mixture is active. Previously, adding a control with
  no information could change a pinned family's score. The order among
  intervals is unchanged.
- Gibbs scoring returns analytic conditional moments and zero Monte Carlo
  error when all informative observations are exact pins. Families with
  intervals keep their original random streams. For nuclear families at
  high h², a quadrature failure now explains how to retry with more nodes.
- `estimate_liabilities` accepts per-person `age_entry` for prediction.
  At a landmark before entry, relatives contribute no phenotype and the
  proband state is `not_yet_entered`. The default assumes coverage from
  birth. Set `min_cip` to change the incidence floor (default 1e-5).
- Fix tetrachoric estimates and standard errors near perfect association
  and avoid overflow in the liability-scale conversion at very low
  prevalence. The moment fitter now warns about rare outcomes, drift and
  dependent batches. Its reported Monte Carlo error can be too small even
  for a stable trace. Prefer pairwise fitting for rare traits when the
  threshold and sampling assumptions hold. See [the fixed-cohort check](benchmarks/RESULTS.md#5-heritability-fitting-bench_fit_heritabilitypy).
- Reject hidden covariance and liability inputs, ambiguous IDs and output
  names, invalid repair controls, cyclic ancestry, negative observation
  ages, invalid simulation dates and non-increasing logistic curves. Allow
  for lower-precision rounding when a CIP endpoint equals `k_pop`. Warn
  about conflicting parent roles and parents with more than 50 children.
- Reuse PA pin solves across missingness patterns and chunks, share folds
  between output targets where possible, and reduce pairwise data copies.
  Register scoring uses a compiled dense kinship fill when available and
  accounts for ancestry depth when choosing a route. Numba can compile
  in memory on installations without a writable cache. The [paired timings](benchmarks/RESULTS.md#38-which-changes-saved-time)
  show where these changes saved time.
- The calibration driver now seeds the fitter separately from bootstrap
  resampling and can save each replicate and its seeds with `--out`.
  Static multi-trait benchmark data and research null resamples
  now use Cholesky factors. This changes seeded draws. The prior SVD
  produced different case labels across two NumPy builds.
- The methods report, overview (revision 11) and seminar (revision 5)
  give the scope of the timing comparisons and limits on PA accuracy.
- Fix `fit_pairwise_multi` stopping near its starting value for rare traits.
  At prevalence 0.0002, all 60 simulated cohorts admitted a likelihood
  improvement with a change in h² larger than 0.1. None did after scaling
  the objective and steps by local sensitivity and checking convergence in
  covariance units. Unresolved fits raise. The tutorial's rg now rounds to
  0.5434 instead of 0.5435 (SE 0.076).
- `estimate_liabilities(use="prediction")` now searches only people born
  before each proband's `index_time`. A later birth could connect the proband
  to an earlier record and change the score: a child born in 2025 moved a 2020
  score from -0.090 to -0.041. People not yet born no longer count in
  `n_relatives`, `n_closure_only` or `degree_max`. A required ancestor born
  at or after the landmark signals inconsistent dates and raises.
- `simulate_under_LTM_multi` rejects a pedigree whose additive relationships
  differ from the role grammar the fitters use. Siblings listed without their
  parents were simulated as unrelated, and a sibling-only fit then returned
  h² = 0.05 for a true 0.35.
- `simulate_register_liabilities` requires the incidence curve to start at 0.
  A positive first value recorded every earlier onset at the first age, where
  scoring pinned it: with 10% incidence at the first knot, affected founders'
  mean genetic score was 0.641 instead of 0.877. The tutorial, the overview
  demonstration and the register benchmark now anchor their curves at birth;
  the tutorial output and the demonstration's reported numbers are unchanged.
- `get_relatedness` no longer lowercases roles, so `S1`, `G` or `O` raises in
  every fitter and estimator. Additive relatedness read `S1` as a sibling while
  the sibship kernel did not, which turned a sibling-only design into an
  apparently identified A + C fit (A = 0.37, C = 0.21).
- `families_from_columns` keeps each id of a list as given. A list mixing
  integers beyond int64 with other numbers became float64, where neighbouring
  ids collided: `[2**63, 2**63 + 1, 25]` gave two families, and the merged
  proband's score moved from -0.144 to +0.177. String-id lists also group about
  20% faster.
- Reject masked entries in diagnoses, event codes, ages, birth and index
  times, incidence curves, bounds, family columns, weights, tetrachoric data,
  Gibbs fixed values, mixture inputs (`K_i`, `K_pop`), prevalence and
  liabilities passed to onset conversion. Reading a hidden diagnosis
  changed Kaplan–Meier incidence from 0.50 to 0.67.
- `pa_algorithm` and `pa_estimate_batched` check symmetry and positive
  semidefiniteness in correlation units. Previously `[[1, 2], [2, 1]]`
  scaled by 1e-12 passed and returned a posterior with zero variance.
- Pearson–Aitken with the censoring mixture no longer rescans pinned families
  when the estimators have built a strictly positive-definite covariance,
  where no pin can contradict another. On 8,192 seventeen-role families with
  2,740 pin masks, scoring was 5.3× faster at one thread and 12–13× at four to
  eight, with identical estimates and variances. Direct `pa_algorithm` and
  `pa_estimate_batched` calls keep the check, now grouped by sorting (1.32×
  faster at 65,536 families).
- The GWAS sketch adjusts phenotype and genotypes on the same design.
  The methods report describes the exact-binomial case-rate screen and
  the Gibbs sampler's numerical conventions. The 14 December overview and
  seminar rebuild clarified the four-generation design. Across the tested
  settings the PA–Gibbs gap in 1 − correlation was 56–59% of the gap
  between two Gibbs runs.
- The recovery benchmark uses separate streams per size and replicate
  and reports the coverage denominator. We recovered all 11,364 historical
  fits and recalculated uncertainty across sizes accounting for shared seeds.
  The PA–Gibbs comparison now reports paired SEs and states its assumptions.
  Both scripts can save individual results with `--save-replicates`.
  The worked register spans four generations. The ten-replicate GWAS and
  LTFGRS 1.2.0 data are archived beside their scripts.
- In the 5 December revision the seven report figures were redrawn at
  print size, the methods report gained an introduction, a worked example and
  figure-led evidence with its tables in an appendix, and the deck (revision 3)
  was rebuilt around the report figures.
- Benchmark revision of 6 December 2026, with no package change: the one-thread
  comparison with the R packages was rerun against LTFGRS 1.2.0 under a
  corrected warm-up contract (every arm warmed up on the full family set), so
  report Figure 4a and the seminar deck (revision 4) now quote 1,854 ± 25×
  (LTFGRS 1.2.0 PA 8.81 ms per family against LTpred's 0.0048 ms). The archived
  1,425 ± 22× from LTFGRS 1.0.1 stays in the ledger and the methods report;
  under the old contract the current tree gives 117×. The rerun also adds a
  Gibbs-seed control (Pearson–Aitken sits closer to a Gibbs run than another
  Gibbs run does, by a ratio of 0.58), a flip-check script that degrades four
  cells and requires the suite's own metric to flag each one, and ten replicates
  of the GWAS design (causal-SNP NCP ratio 1.49 ± 0.02×). The joint
  polygenic-score and family-score R² of 0.338 is now stated as an upper bound,
  because its weights were fitted against the held-out cohort's true liability.

## 0.8.4 — 2026-12-05

- Fix tutorial section links in the repository and give the report README
  responsibility for the methods PDF's release details.

## 0.8.3 — 2026-12-04

Fixes from the 4 December review.

- Pearson–Aitken does less work per observation mask. Scoring was
  1.36–1.55× faster on four heterogeneous synthetic batches of 20,000
  families at one thread, with identical estimates and variances.
- Chunked PA checks input role columns and bounds before slicing, without
  repeating those checks in the role-array estimator.
- The `[pandas]` extra installs the dependency for `to_frame()`.
- The estimation guide quantifies PA approximation and fold-order effects in
  worked examples. The benchmark ledger and methods report reconcile archived
  values, identify historical timings, and explain how to reconstruct both
  joint-pairwise campaigns.

Fixes from the 2 December review.

- `fit_pairwise` solves one-contrast, one-component fits by a bracketed
  likelihood score. Other single-trait pairwise fits scale the objective and
  component steps by local likelihood sensitivity. The rare-disease fit
  that stopped at h² = 0.5 now finds its boundary maximum at zero.
- Fitters reject overlapping people even when two records share the same
  family ID and member IDs. `bootstrap_fit` can still resample a family
  with replacement.
- `estimate_liabilities` preserves CIP stratum keys, including distinct
  numeric and string labels and composite tuple labels.
- Boolean pandas bounds and mixed Boolean/numeric bound lists raise
  `TypeError` before conversion to floats.
- `fit_pairwise_multi` enforces the residual eigenvalue floor on its
  returned covariance, including at a loose solver tolerance.
- The population case-rate screen uses exact binomial tails for unweighted
  counts, so it accommodates sparse case counts.
- `simulate_followup_records` draws exponential death times at zero
  Gompertz slope and uses a stable inverse hazard near zero.

Fixes from the 16 November review. Its verification reproduced 0.8.2 bit for
bit on the unaffected cases it checked (PA, seeded Gibbs, register scores,
fitters, bootstrap samples, kinship and simulators).

- `bootstrap_fit` no longer aborts on valid population cohorts. The case-rate
  screen runs on the full data only; a resample redraws the same cohort, and
  1–4% of cohorts that pass the screen crossed it in some resample.
- `tetrachoric_table` falls back to the Genz CDF where the Plackett integrand
  divides by zero, instead of raising `ZeroDivisionError` on extreme tables
  (a regression in 0.8.0).
- A person recorded as both father and mother is rejected. It was scored as
  selfing, giving the child inbreeding 1/2.
- `simulate_under_LTM_multi` validates `h2`, `rg`, `residual_re` and the
  shared matrices. With the default shared components, an `h2` above 0.75
  made a trait all NaN, with no cases and all-control bounds.
- Pearson–Aitken rejects contradictory pins on a rank-deficient covariance
  even when Cholesky succeeds by rounding. On the mixture path, a control
  with no remaining incidence (`K_i == K_pop`) is bounded by the lifetime
  threshold, so a pin that forces it above that threshold is rejected.
- `fit_pairwise_multi` accepts boundary fits at a loose `tol` (the cone check
  scales with `tol`), returns PSD component matrices, and rejects a trait
  with no affected or no unaffected members before fitting.
- Boolean, string and complex bounds raise `TypeError` in the estimators,
  fitters and `families_from_columns`; a status column passed as bounds
  became pins at 1 and 0.
- `simulate_under_LTM_single` puts an interval case's lower edge at the end
  of the recorded age bin under every onset model; with `liability_dependent`
  onset, half the case liabilities fell below their bound.
- Input checks: misaligned status/age/prevalence and non-finite ages in
  `age_thresholds`/`pa_thresholds`; non-finite, non-square or asymmetric
  input to `correct_positive_definite`; a non-bool `add_ind` (where 0.7.x
  took `n_fam`) and a bool `h2`; non-finite `n` or infinite `z` in
  `liability_r2_from_z`; a non-bool `fraction` or NaN `maf` in
  `probit_liability_r2`; an invalid incidence curve or prevalence in the
  simulators; a `phen_names` list of the wrong length. `h2 + c2 + m2` may
  exceed one by 1e-12 of rounding, and `construct_covmat_multi` symmetrises
  the correlation matrices it accepts.
- Smaller: a NaN Monte-Carlo SE triggers the unconverged warning; 0-d integer
  arrays work for every Gibbs integer control; `families_from_columns` keeps
  tuple ids as one key per row; the kinship mixture accepts one family's 1-D
  `K_i`/`K_pop`; the moment fitters accept scalar bounds beside (1, 1) arrays.
- The methods report now proves the bound behind the register driver's
  skipped covariance repair, and a test compares the skip with the repair.
  Four deleted `run_benchmark.py` provenance tests are restored. Tests that
  need phensim skip without the `[sim]` extra. The boundary test that failed
  on SciPy ≤ 1.15 hit SLSQP's iteration limit and now sets `maxiter`. CI runs
  the pandas tests and the public-workflow smokes at the dependency floors.

## 0.8.2 — 2026-11-11

- PA mixtures retain small positive conditional variances instead of treating
  them as deterministic. The previous relative cutoff could skip an informative
  relative or return a target mean outside its supplied bounds.
- `rtmvnorm_gibbs` requires a positive integer `n_sim`, rejecting Boolean and
  non-integer values before sampling. A single retained draw remains valid.
- `pa_thresholds` accepts per-person prevalence arrays. Bootstrap seed semantics
  are documented, and Gibbs array bounds are coerced only by the shared gate.

## 0.8.1 — 2026-11-04

Correctness fixes following the 4 November review:

- IPW marginal case-rate discrepancies warn rather than reject a fit. The
  Kish-scaled trigger is an uncalibrated diagnostic, not a valid binomial
  test under outcome-dependent weights. Population-sampling checks still
  reject gross inconsistencies.
- PA mixtures use stable tail masses and weights. Families with no active
  mixture observations retain joint pin conditioning even in mixed batches;
  their scores now agree with ordinary PA.
- Gibbs groups missingness patterns with one stable sort instead of scanning
  the whole cohort once per pattern. Group membership and seeded draws are
  unchanged. Disabling the tetrachoric PSD check skips its eigendecomposition.
- Exact recorded onset at the age-zero clamp retains an unbounded upper
  liability interval. Register simulation rejects invalid CIP curves and
  nonfinite or negative follow-up ages before drawing. Calendar placement
  rejects parent-child constraints collapsed by co-parent grouping.
- Moment fitters accept the one-column bounds produced by
  `families_from_columns` on current NumPy. Population score exports preserve
  tuple-valued person IDs as scalar join keys. Scientific comments and the
  methods report follow the corrected contracts.

The preceding cleanup pass preserved PA, seeded Gibbs, kinship and
register-pipeline outputs bit for bit against 0.8.0, with and without Numba;
the corrections above intentionally change the affected cases.

- Docstrings and the estimation/inference/CIP/data-preparation guides are
  cut to contract and equations; repeated derivations now live only in
  `docs/algorithm.md` and the methods report. Benchmark scripts state the
  question, arms and output file; numerical claims stay in
  `benchmarks/RESULTS.md`.
- Duplicated bookkeeping removed: one heritability check shared by the
  covariance constructors; the object estimators validate and group families
  in a single pass; the PA mixture's global K-pair gate runs on the stacked
  groups instead of a separate pre-pass over every member; dead
  plotting-era `panel_*` lists deleted from the benchmark scripts (CSV rows
  unchanged).
- Register scoring skips the positive-definiteness repair check when the
  existing eigenvalue bound already certifies the reduced covariance
  (λmin > 1e-6, far above the repair threshold); the repaired path is
  unchanged elsewhere.
- Tests: the remaining `unittest` classes in the CIP, pedigree and
  tetrachoric suites are plain pytest, and overlapping validation cases are
  folded into shared tests. Numerical oracles (R locks, closed forms,
  product-limit reference) are untouched; the Gibbs batch-independence
  check now lives in the chunked suite with the same missingness pattern.

## 0.8.0 — 2026-11-03

Cleanup release (a minor bump: the removals below are breaking
for code that used them). No estimator, fitter or sampler changes its model;
the deterministic PA and R-lock scores are unchanged.

- **Breaking:** `h2` is now required by `get_relatedness`,
  `construct_covmat_single` (keyword-only) and
  `construct_covmat_from_kinship`; the stale `h2=0.5` defaults are gone (the
  estimators have required `h2` since 0.7.0, so a constructor could silently
  build a covariance for the wrong disease).
- **Breaking:** the `n_fam` count-mapping family specification is removed
  from the covariance constructors, `simulate_under_LTM_single` and the
  research sex-limitation/nurture constructors. Spell the family once, as
  `fam_vec=["m", "s1", "s2"]`.
- **Breaking:** `method="aitken"` and `method="pearson_aitken"` are no
  longer accepted; the Pearson–Aitken engine is `"pearson-aitken"` (alias
  `"pa"`).
- **Breaking:** internal primitives that leaked as public names are now
  private: `batch_means`, `gibbs_estimate_batched`, `gibbs_advance` and
  `as_bounds` (and `gibbs_advance_moment` in `research/`). Their arguments
  were never checked; use `estimate_liability` / `rtmvnorm_gibbs`.
- Tetrachoric estimation solves the saturated-model root
  `p_both(rho) = a/n` by Brent's method on Plackett cell probabilities (the
  pairwise fitters' engine), with a closed-form observed-information SE.
  Estimates move by up to ~2e-7 (the old bounded optimizer was the loose
  side) and each evaluation is about 3× faster than the Genz CDF it
  replaces (kept only as an extreme-corner fallback). This closes review
  09f F8.
- Faster, with numbers unchanged to rounding: the Aalen (1978) variance in
  `aalen_johansen_cip` is three cumulative sums instead of a Python loop
  over the age grid; plain (non-mixture) Pearson–Aitken rows no longer
  compute a mixture component that is multiplied by zero; far-tail
  truncated-normal moments take one quadrature pass instead of two;
  `correct_positive_definite` runs one `eigvalsh` per shrink step instead
  of up to three. Tail probabilities are spelled `Phi(-x)` instead of
  `1 - Phi(x)` throughout, and the logistic CIP uses `expit`, so extreme
  ages/liabilities no longer lose digits (or warn) before clipping.
- Tests: a `slow` tier (15 sampling-heavy tests, ~25 s of the 55 s suite)
  runs once in CI instead of on every matrix leg; local `pytest -q` still
  runs everything. A handful of tests duplicated by stronger ones (the
  loose PA-vs-Gibbs correlation smoke, seed-block arithmetic, fixture
  metadata, benchmark-runner plumbing) are deleted.
- Benchmarks write CSVs only: the per-script matplotlib plotting (~975
  lines; the PNGs were gitignored and never cited) is removed, which also
  removes the silent no-matplotlib environment trap.
- Docs: `docs/MAINTAINING.md` replaces `ROADMAP.md`, `RELEASING.md`,
  `REVIEWS.md` and the archived 09f review text (open and declined
  findings kept; resolved findings are in this changelog); the redirect
  stubs and the hand-maintained advanced-API tables in `api.md` are gone
  (the generated reference below them already lists every name).

- phensim is on PyPI since 1.0.0: the `[sim]` extra now requires
  `phensim>=1.0.0`, and the install docs and the missing-phensim `ImportError`
  name that extra instead of the 0.7.5 git install.
- Documentation and comment review: wrong or stale statements in the docs,
  tutorial, docstrings and code comments are corrected and restated text is
  cut. The case-rate warning now quotes the RESULTS §29 dose (1.51× inflates
  h² by +0.48), and the `kinship_cache_size=0` warning says a full default
  cache holds about 30 MB. The methods report and RESULTS §15 now quote the
  committed v0.6.2 artifacts, and the PDF is rebuilt.
- The HAPNEST template (`benchmarks/hapnest/config_ltfh.yaml`) now lists
  overrides in HAPNEST's own nesting; the old file put the output path and
  sample count where HAPNEST does not read them.
- The left-truncation CIP test now has late entrants after the first event,
  so an estimator that ignored entry ages would fail it.

## 0.7.7 — 2026-10-17

- Consolidate overlapping tests, shorten Gibbs chains used for identity checks,
  and share the moment fitters' observation validation without changing the
  numerical kernels.

## 0.7.6 — 2026-10-16

- Cross-check core and indexed pedigree kinship directly against phensim on shuffled, inbred pedigrees with unknown parents; retain the optional simulation dependency and align its CI pin.

## 0.7.5 — 2026-10-15

### Fixed

- Gibbs scoring and raw draws supplement coordinate sweeps with joint Gaussian
  moves in strongly coupled blocks, correcting slow exploration and understated
  Monte Carlo errors for nearly collinear traits. Seeded draws change in those
  blocks; ordinary blocks and the moment fitters retain their coordinate sweeps.
- Same-side half-siblings share the `C` environment with each other, consistent
  with the role grammar's implied shared second parent and additive covariance.
- Low-level PA rejects linearly dependent interval observations on singular
  covariance support instead of returning moments for impossible events.
  Singular target rows and exact pin conditioning remain supported.
- The methods explain the common-threshold moment-fitting restriction as a
  validation boundary; heterogeneous known thresholds do not invalidate total
  expectation under a correctly specified conditional model.
- Heritability and variance-component fits drop wholly unobserved families, which
  only slowed convergence and pulled estimates toward the starting values.
- The pid-overlap check treats a repeated `fam_id` as one cluster only when the
  members match; a reused label over different pedigrees sharing a person now raises.
- The PA-FGRS censored-control mixture weights the control and future-case
  components by the mass left above a finite `lower`; a `lower` at or above the
  lifetime threshold leaves only the future-case component.
- `estimate_liability_gibbs_arrays` and Gibbs `estimate_liability_from_kinship`
  warn when `max_rounds` is exhausted above `tol`.
- The kinship singleton shortcut validates `target` (integer 0) before use.
- `bench_quadrature.py` and RESULTS 35 state that the timings use one pinned
  lifetime threshold, not personalised onset bounds.
- `rtmvnorm_gibbs` validates `params` against `covmat`: a `(P, sd)` pair
  computed from a different-size covariance reached the jitted sweep, which
  indexes the bounds with its own length — an abort or segfault (observed both),
  not an exception — and now raises `ValueError` naming the expected shapes.
- Gibbs draws on far-tail intervals that reach the subnormal survival range
  (bounds near ±38 or beyond, e.g. `[38.45, 38.46]`) hand off to the
  tail-ratio quantile earlier: the inverse-CDF interpolation had only a
  handful of representable probabilities there, and 20000 draws came out as a
  single repeated value. The route now takes over below 2^-1050 survival
  probability, where fewer than ~2^24 distinct draws remain.
- Unseeded samplers draw fresh entropy instead of continuing whatever RNG
  state a previous seeded call left: the Gibbs estimators (`seed=None`
  families drew from the Numba worker-thread RNG), `rtmvnorm_gibbs` (the
  serial sweep) and the fitters (the persistent-chain generator) all reseed
  on every call, `seed=None` from OS entropy. Previously the same script
  produced bit-identical "unseeded" results in every fresh process once any
  seeded call had run. Unseeded estimator families also become
  scheduling-independent, like seeded ones.
- The covariance constructors reject `h2 <= 1e-8` by name (single-trait,
  multi-trait and kinship): the smallest eigenvalue of the `g`-`o` block is
  about `h2`, under `correct_positive_definite`'s strict-PD floor, so such
  values used to pass the documented `(0, 1]` domain check and die
  downstream with the opaque "unable to enforce a positive-definite
  covariance matrix" error. That error now names tiny `h2`, `h2 = 1`
  collinearity and near-singular relatedness as the usual causes, and the
  `h2` docstrings state the `(1e-8, 1]` domain.
- `scripts/check_evidence.py` pins `bench_scaling.csv` by its SHA-256 instead
  of resolving a `v0.4.0` tag that was never pushed; the docs CI job had
  failed on `main` since v0.7.4.
- `docs/inference.md` again states the cost difference between the sampling
  and deterministic fitters (lost when the method guide was retired in
  v0.7.4). Speedup figures for v0.7.1 and v0.7.4 that no committed artifact
  backs are restated qualitatively below.
- A register-driver test now shows that `cip_by_stratum` routes each record
  to its own curve; before, only permutation invariance was tested.
- A family's Gibbs score no longer depends on the other families it is
  sampled with. The sampler integrates out each family's own unbounded
  coordinates (Algorithm G, step G2) instead of those unbounded in every
  family of a batch, so the chunked drivers reproduce the array functions bit
  for bit and later convergence rounds cannot change a family's chain.
  **Seeded Gibbs values change** for families whose unobserved relatives
  differ from others in their structure group (the draws target the same
  posterior, but stored seeded results for such cohorts -- regression
  snapshots, recorded draws -- no longer reproduce); cohorts where every
  family has the same observed roles are bit-identical.
- The PA-FGRS mixture path applies the same pin checks as ordinary PA. A pin
  on a coordinate that earlier pins already determine (for example one person
  recorded twice) crashed with an opaque `SystemError`; it now scores as the
  single pin does, and contradictory pins raise `ValueError`. Other mixture
  scores are bit-identical.
- The PA pin-compatibility checks absorb storage rounding at the bounds'
  stored precision. A coherent configuration whose pin and the bound it
  determines round to opposite sides at float32 (the batched APIs'
  memory-saving dtype) was rejected as a contradiction by both PA paths; it
  is now accepted, while pin-versus-pin contradictions keep the tight
  float64 tolerance.
- `fit_heritability` and `fit_variance_components` reject `n_iter - burn_in < 4`
  before sampling; the whole fit used to run first and then fail inside the
  batch-means SE.
- `observed_to_liability_h2`, `liability_to_observed_h2` and
  `liability_r2_from_z` raise on a NaN or infinite `pop_prev`/`prop_cases`
  instead of returning NaN, as `ltpred.thresholds` already did.
- `estimate_liability_quadrature_arrays` accepts a length-one `out` sequence
  (`("genetic",)`), like the other single-column array APIs.

### Changed

- `simulate_pedigree` and `simulate_register_liabilities(method="mendelian")`
  draw through [phensim](https://github.com/bvilhjal/phensim)'s
  `simulate_pedigree` and `mendelian_draw`, which were extracted from this
  module, and need the new `[sim]` extra (`phensim>=1.0.0.dev6`; numpy-only, on
  GitHub, not PyPI -- see the README). Seeded output is byte-identical, and
  ltpred still parses the pedigree (its missing-id set, pandas NA included).
  `simulate_pedigree` now validates its arguments: `n_founder_pairs` must be
  an integer >= 1, `gens` an integer >= 0 and `remarry` in [0, 1] (zero
  counts used to return an empty pedigree and an out-of-range `remarry` acted
  as never/always), and `rng` may also be an integer seed or anything
  `numpy.random.default_rng` accepts. `pedigree_birth_times` stays here:
  phensim's copy refuses generation-skipping matings, which this one places
  for real pedigrees.
- Gibbs per-family seed derivation mixes the user seed through an odd-
  multiplier bijection on uint32 before laying out the per-family blocks.
  With the raw value, seed `s` family `i` round `r` and seed `s + 1` family
  `i` round `r - 1` named the same stream, so replicate loops over
  consecutive seeds (`for rep in range(R): ... seed=rep`) resampled each
  other's draws — with identical rows and `max_rounds = 1` bit for bit.
  Seeded results change (every seed maps to a new block); reproducibility
  given `(seed, row order, max_rounds)` is unchanged. The
  `docs/validation.md` Gibbs-SE quote was re-derived for the new streams
  (0.0066 → 0.0065, within Monte-Carlo error of the old value).
- Small PA batches run on serial kernels. Below 128 families per batch (or
  per observation-mask group), the Pearson–Aitken fold skips the
  parallel-kernel launch, whose fixed cost a small batch never repays; values
  are identical either way. This removes most of the per-chunk overhead of
  the chunked/streaming drivers on pin- and censor-rich bounds, where each
  chunk otherwise launched one parallel kernel per mask group.
- The Gibbs convergence loop computes each structure group's collapse
  invariants (BLUP map, kept-block conditional-regression factors) once
  instead of per round; `gibbs_estimate_batched` accepts a caller-owned cache
  dict for the same purpose. Draws and summaries are bit-identical.
- PA-FGRS mixture folds skip absent relatives, exactly as the no-mixture
  kernel already did: an absent row carries no bound and no mixture pair, so
  folding it was a no-op that injected last-ulp rounding into the posterior
  variance. A family with extra absent relatives now scores bit-identically
  to the same family with those rows deleted; other mixture scores are
  unchanged (variances move at most one ulp).
- Member pid normalization is cached on the instance (invalidated when
  `pid` is reassigned), so repeated validation of the same family objects —
  every bootstrap resample revisit — no longer re-normalizes every pid.
- The register driver reuses the extracted pedigree's member indices instead
  of rebuilding them per proband. Scores are bit-identical.
- `simulate_pedigree` keeps an id→row index, so the check that stops recorded
  siblings from mating is O(1) instead of rescanning the id list four times per
  candidate pair. That loop was quadratic in the mating pool and dominated
  register simulation at population scale: 4.9 s to build 45,048 people against
  0.04 s now, 8–116× across 150–2,500 founder pairs. Pedigrees are
  bit-identical — the index consumes no randomness and reorders nothing — so no
  committed register benchmark moves; checked over 24 configurations and
  317,068 people, comparing the id and both parent columns, birth times, and
  the Mendelian draw with its inbreeding diagonal.

### Added

- `bench_personalised_compare.py` locks the LT-FH++ features the classic
  R-package lock does not cover: age-CIP personalised bounds (pinned cases,
  censored controls) against LTFHPlus Gibbs, and the PA-FGRS censoring
  mixture against LTFGRS `useMixture=TRUE` (RESULTS section 34). Building it
  found an input-contract difference: LTFGRS consumes the censored control's
  passed `upper` and double-corrects an age-specific bound (corr 0.71), so
  the lock writes each package its own encoding. Censored-cohort fixtures
  extend `tests/test_r_lock.py`, so both locks run in CI without R.

- `bench_quadrature.py` gives the quadrature engine — previously in no
  benchmark — its accuracy reference role: PA matches it to RMSE 1.5e-3 on
  the engine's documented scope, and quadrature costs ~25x PA and ~4% of Gibbs
  (RESULTS section 35). `bench_population_scale.py` records cohort-scale
  throughput of the register pipeline and the array PA (section 36).

### Removed

- `ltpred.gibbs.gibbs_advance_moment` and `_offset_seed`, used only by the
  checkout-only `research/` fitters, moved to `research/advanced_fitting.py`
  (outputs bit-identical). The private compatibility wrapper
  `fit._prepare_group_vc` and an unreachable branch in `fit_pairwise` are
  gone. `bench_calibration.csv` drops its ten all-NaN `*_gibbs` columns.
- The 19 committed benchmark figures (2.2 MB of PNG). Nothing linked them and
  the CSV beside each script is the evidence; scripts still draw the figures
  locally, `benchmarks/*.png` is gitignored, and `run_benchmark.py` accepts
  only CSV artifacts.

### Tests

- `test_review_regressions.py` is split into the module test files; the three
  benchmark test files are one `test_benchmarks.py`; `test_validation.py`
  merged into `test_validation_numbers.py`. Two duplicate tests are removed,
  and tests no longer pass Gibbs controls to the PA default (suite warnings
  12 → 1).

### Documentation

- Condensed this changelog and the benchmark ledger (`RESULTS.md` 1,904 →
  1,462 lines, no result changed); merged the six dated reviews into one
  [review ledger](docs/MAINTAINING.md) of open, declined and resolved findings;
  merged `docs/PAPER_PLAN.md` into the roadmap (now in `docs/MAINTAINING.md`), whose priorities now
  include the open review findings; dropped redundant files from the
  benchmark evidence capsules.
- Every core algorithm is stated step by step in its module docstring, with
  the methods report's step names: G (Gibbs), P (Pearson–Aitken with the
  pin reduction), M (censoring mixture), Q (quadrature), K (kinship),
  R (register driver), H (moment fit) and L (pairwise likelihood).
  `docs/algorithm.md` gains a numbered summary of each. Docstring-only
  changes; three docstrings that misstated the code are corrected (the
  batched Gibbs SE denominator, `liability_r2_from_z(subtract_null=False)`,
  and an unconditional claim that chunked Gibbs reproduces the array API).
- A second audit checked every public docstring, user guide, benchmark header
  and the methods report against the code. Parameters, result fields, errors
  and warnings that went undocumented are now stated (`fit_pairwise*`,
  `tetrachoric`, the h² bridges, the thresholds, `estimate_liability`,
  `families_from_columns`); the API pages parse NumPy-style sections; private
  helper names are gone from user-facing text. Corrected claims include the
  Gibbs seeding contract (Numba's thread RNG, not NumPy's global one), the
  chunked-Gibbs equivalence, `Covmat.matrix` in the research examples,
  benchmark arm counts, run commands and output names, and speedup ratios
  that no committed artifact backs. The methods report now states P1's fold
  order, per-family G2 collapse, the G4 far-tail approximation, G6 rounds,
  Algorithm Q's refinement and mode rules, and the case-rate screen's exact
  thresholds (PDF rebuilt).

## 0.7.4 — 2026-09-25

### Performance

All outputs are bit-identical.

- The register driver certifies each proband's kinship once (one `eigvalsh`
  per proband, down from three) and builds dense `A` directly from the parent
  graph's integer indices. The dense-versus-selected kinship rule compares
  requested pairs with `0.03·m²`, so deep pedigrees stop switching to dense
  too early.
- Family-free, non-inbred probands on the kinship route use the scalar ADuLT
  moments; single-family PA calls skip batch routing.
- The PA object path stacks each structure group's members in one pass
  instead of per-member scalar writes.
- `construct_covmat_multi` builds one shared-DNA table instead of re-parsing
  roles per phenotype pair. The fitters share one stacked member-bounds array
  across their guards, and `_probability_limits` is memoised.
- `estimate_liability_gibbs_chunked` builds each chunk's seeds from its
  global offset, restoring the bounded-memory promise at very large `F`.

### Fixed

- `estimate_liabilities` warns that `kinship_cache_size=0` disables
  ancestor-pair reuse (much slower, no real memory saving).
- The v0.4.0 array-API scaling figures are attributed to their tag and thread
  count rather than described as current; `check_evidence.py` pins them and
  integrity-checks every committed `results.json` capsule.

### Documentation

- Onboarding is consolidated into Getting started and the executable
  tutorial; the vignette's tested examples became Numerical checks
  (`examples/validation.py`). The web model reference is shortened, with full
  derivations in the methods PDF.

## 0.7.3 — 2026-09-24

### Changed

- Identified relatives now require a proband `o` row with its `pid`; for
  prediction keep that row with `(-inf, inf)` bounds. Pandas NA/NaT and
  shared missing markers are recognised in family and register inputs;
  unlisted zero parent markers are unknown. Duplicate probands and empty
  family lists are rejected.
- Register scoring and CIP estimators are in the curated public namespace.
  Results gain `to_dict` and optional-pandas `to_frame`. Non-default Gibbs
  controls passed to deterministic engines warn.
- `simulate_register_liabilities(method="mendelian")` draws exact pedigree
  innovations, including inbreeding, without a dense matrix. The `dense`
  default keeps its seeded draws.

### Performance

- Quadrature node moments are compiled; identical deterministic bound rows
  are scored once. String-pid validation is faster.

### Fixed

- `from ltpred import tetrachoric` returns the function in every import order
  (previously the submodule could shadow it). The module remains importable
  by its dotted name.

## 0.7.2 — 2026-09-23

### Changed

- Array and chunked estimators share their validation; the pairwise fitters
  share their cluster sampling-covariance code. Chunked scoring writes
  directly into the output arrays; Gibbs keeps variances only when
  `return_var=True`. Signatures and seeded draws are unchanged.

### Fixed

- Duplicate-person checks normalise `pid`s (`"sib"`, `" sib "` and `b"sib"`
  are one person), and scoring rejects one non-missing `pid` under two roles
  in a family (a duplicated sibling record used to count twice).
- `families_from_columns` rejects a `fam_id` column mixing strings and
  non-strings (NumPy merged `[1, "1"]`).
- Concurrent calls from Python threads no longer abort the process on Numba's
  `workqueue` threading layer (the macOS wheel's only layer).
- The numerical-check decile calibration uses a stable sort, so its figures
  no longer depend on platform.

### Performance

- `estimate_liabilities` validates each CIP curve once per call, not per
  proband; `estimate_liability_gibbs_batches` builds only the current batch's
  seeds.

## 0.7.1 — 2026-09-23

### Added

- Chunked array drivers (`ltpred.chunked`): `estimate_liability_pa_chunked`,
  `estimate_liability_gibbs_chunked` and the `*_batches` generators stream
  homogeneous family batches with a bounded working set. `h2` is required.
- Public simulation generators, so an installed user can simulate every
  supported route: `simulate_pedigree`, `pedigree_birth_times`,
  `simulate_register_liabilities` / `RegisterSimulation`,
  `simulate_followup_records` / `FollowupSimulation` and
  `simulate_under_LTM_multi` / `MultiTraitSimulation`. The benchmarks now call
  these, pinned bit for bit by a test.
- `docs/tutorial.md`, an executable simulated-register analysis checked
  block by block by `tests/test_tutorial.py`.

### Changed

- **Seeded simulations changed values.** `simulate_under_LTM_single` draws
  through the unique Cholesky factor instead of `rng.multivariate_normal`'s
  SVD, whose sign depends on the LAPACK build, so seeds now agree across
  machines. The distribution is unchanged; the families a seed produces are
  not. `h2 = 1` lifts the spectrum by ~1e-12 to keep a unique factor.
- The README quickstart simulates with `use_age=False`, matching the quoted
  figures.

### Performance

Outputs are unchanged. The speedups were measured during development; the
committed v0.7.1 time/memory capsule covers graph construction, PA and
register scoring, not these three changes.

- `kinship_from_pedigree` fills one vectorised row per individual.
- `estimate_liabilities` uses a dense matrix over the extracted pedigree when
  selected pairs are numerous.
- `simulate_under_LTM_single(use_age=True)` computes control thresholds once
  per role; the fitters' guards are vectorised.

### Removed

- `examples/joint_inference.py`, `examples/role_pipeline.py` and
  `examples/ltfh_power_demo.py`; the tutorial and quickstart cover them.

## 0.7.0 — 2026-09-16

### Added

- `fit_pairwise_multi`: opt-in joint liability-scale heritabilities, genetic
  and residual environmental correlations, with optional multivariate
  sibship/couple components, per-trait thresholds, missing phenotypes and
  positive family IPW. PSD fits from aggregated binary-pair counts, with
  conditional family-cluster SEs withheld at covariance boundaries.
- `benchmarks/bench_pairwise_multi.py` and `bench_pairwise_recovery.py`:
  recovery, SE calibration and coverage for the pairwise fitters.
- The R lock gains an LT-FH++ age-of-onset cohort under both case encodings
  (point pin and one-sided interval) against LTFHPlus 2.2.0 and LTFGRS 1.0.1.

### Changed

- **Breaking:** `h2` is required by `estimate_liability`,
  `estimate_liabilities`, `estimate_liability_pa_arrays`,
  `estimate_liability_gibbs_arrays`, `estimate_liability_from_kinship` and
  `estimate_liability_quadrature_arrays` (the `0.5` default was removed).
- Benchmark numbers have one prose home, `benchmarks/RESULTS.md`;
  `check_evidence.py` recomputes every cell of the static paper tables.

### Fixed

- Haseman–Elston and research fits reject covariance models unidentified by
  the jointly observed phenotypes.
- Quadrature no longer refuses families whose posterior mode is already
  stationary (49 → 0 refusals over 1,200 random families), and its refinement
  error reports the change the acceptance criterion tests.
- Benchmark scripts parse arguments (`--help` no longer overwrites a CSV),
  and precision panels no longer crash on zero spread.

### Removed

- The 2026-09-05 efficiency pilot and its 2.3 MB capsule; orphaned paper
  tables and artifacts; `research/pipeline.py`; dead helpers
  (`pearson_aitken._tnorm_mean` / `_tnorm_var`, `fit._prepare_group`).

## 0.6.2 — 2026-09-09

- Documentation only: the clean-source v0.6.1 versus v0.6.0 time/memory rerun
  is recorded and bound by the evidence check.

## 0.6.1 — 2026-09-09

### Performance

- PA groups observation masks by their byte representation and avoids
  identity-permutation copies; parent-graph construction builds ordered
  sibling lists directly. Outputs unchanged.

## 0.6.0 — 2026-09-05

### Added

- `method="quadrature"`: additive nuclear-family liabilities by integrating
  at most two parental factors, with refinement diagnostics
  (`quadrature_error`, `quadrature_nodes`). Excludes C/M, inbred or extended
  pedigrees, multiple traits, the censoring mixture and `h2 = 1`.
- `fit_pairwise`: opt-in A/C/M fits from common-threshold binary family data,
  with population/IPW sampling and independent-family sandwich SEs.

### Changed

- Ordinary PA marginalises absent observations and conditions all pins
  jointly before folding intervals. **This changes some pinned-family PA
  scores**; pin-only inputs and pins followed by one interval are now exact.
  The PA-FGRS mixture keeps its semantics.
- The register driver computes selected relationships from the complete
  ancestry graph with bounded reuse (`kinship_cache_size`).

## 0.5.2 — 2026-09-04

### Added

- Register-driver diagnostics: `PopulationScores.frac_records_with_unresolved_parents`
  (zero resolved parents raise, more than half warn) and, under
  `use="prediction"`, `PopulationScores.proband_state`
  (`disease_free_and_followed`, `prevalent_case`, `exited_before_index`).
  Scores are unchanged.

### Changed

- CI pins BLAS/OpenMP threads to 1 for deterministic R-lock comparisons.

## 0.5.1 — 2026-08-30

- Documentation only: the vignette and methods note follow the public
  register driver; the total-variance check is interpreted correctly.

## 0.5.0 — 2026-08-30

### Added

- A supported `ltpred.pipeline` (`PopulationScores`, `estimate_liabilities`):
  pinned-onset PA scoring from population trio records and empirical CIPs,
  for GWAS or prospective prediction.
- Arbitrary-pedigree scoring accepts shared-environment kernels
  (`c2`/`c_kernel`, `m2`/`m_kernel`), validated and never guessed from `A`.
- The user vignette, pipeline figure and MkDocs site theme.

### Changed

- **Breaking:** the six public threshold/conversion helpers require an
  explicit `pop_prev`.

### Fixed

- `extract_pedigree(max_degree=...)` marks kinship-only ancestors as
  `closure_only`, and the register driver keeps them uninformative by default
  (`condition_closure=True` opts in).
- Prospective register scoring censors each relative at their own age at a
  shared calendar `index_time`.
- `fit_heritability` and `fit_variance_components` reject a `pid` in more
  than one family; an empty family raises instead of returning the prior.
- `tetrachoric_table` rejects fractional and non-finite counts;
  `correct_positive_definite(correction_limit=0)` rejects instead of
  correcting once; `n_fam={"s1": 1}` keeps role `s1`.
- Near-symmetric kernels are canonicalised before inference.
- Documentation: the liability covariance is `h2 A + c2 C + m2 M + e2 I`
  (unit diagonal), not `h2 A`; Falconer's `h2 ≈ 2ρ` uses parent–offspring,
  not sib, pairs.

## 0.4.2 — 2026-08-21

- The PA censoring mixture keeps the scalar-bound diagnostic; benchmark
  provenance is hashed in one JSONL row per run.

## 0.4.1 — 2026-08-20

- Reconciled the benchmark ledger, docs and PDF with the committed CSVs and
  added `scripts/check_evidence.py`. Hardened mixture, missing-family-ID and
  finite-input validation; made the PGS joint score genuinely held out.

## 0.4.0 — 2026-08-20

### Changed

- **Breaking:** `estimate_liability_from_kinship` returns `(est, se, var)` on
  both engines.
- The Gibbs batch-means SE divides by the draws that enter the batches (R
  `batchmeans` convention; 0.07% at the default `n_sim`).
- Declared platforms are Linux and macOS, as tested.

### Added

- `tests/test_r_lock.py`: locked LTFHPlus 2.2.0 / LTFGRS 1.0.1 reference
  scores, checked without R.
- CI: Python 3.10/3.11/3.14t legs, a wheel build-and-import job and GitHub
  Pages deployment.

### Fixed

- Threshold helpers use `Φ⁻¹(1 − p) = −Φ⁻¹(p)` and no longer lose the far
  tail (`p ≤ 2**-54 ≈ 5.6e-17` gave `+inf`).
- `families_from_columns` length-checks optional columns and rejects textual
  and NaN `fam_id` sentinels (`""` merged unrelated probands).
- The public PA and array estimators validate bound shapes against the
  covariance, roles and target; coincident infinite bounds are rejected; a
  length-1 `h2` vector is a scalar.

### Removed

- The prose-number guard scripts, provenance capsules and their meta-tests;
  the benchmark suite went from 31 to 26 scripts without losing evidence.

## 0.3.4 — 2026-08-15

- Gibbs collapses coordinates untruncated in every family of a structure
  group (Rao–Blackwellised genetic means; same estimand, fewer coordinates).

## 0.3.3 — 2026-08-15

- `use_mixture=True` no longer raises when one structure group has no
  censored control of its own.
- Added `bench_ltfhplus_compare.py`, the locked comparison with R LTFHPlus
  and LTFGRS.

## 0.3.2 — 2026-08-15

- Strict validation of binary phenotypes and event indicators; rounded onset
  times are encoded as recording-bin bounds. The two variance-component APIs
  share one engine, and bootstrap resampling keeps family weights aligned.

## 0.3.1 — 2026-08-14

### Added

- `sampling="ipw"` with per-family weights on `fit_heritability` and
  `fit_variance_components`; `sampling="population"` runs a per-role binomial
  case-rate screen (z ≥ 6) against gross ascertainment.
- `bench_ascertainment.py`: what moment fitters return on selected samples.
- `simulate_under_LTM_single`: `onset_model` (`threshold_crossing`,
  `stochastic`, `liability_dependent`), `case_encoding` and
  `onset_resolution`.
- Gibbs reports the posterior variance (`LiabilityResult.var`).
- Public type annotations; the technical report; CI jobs for the
  pure-Python fallback, the dependency floor and the examples.

### Changed

- **PA `out="full"` is the same estimand as Gibbs**: a lone case no longer
  returns 0.
- `estimate_liability_from_kinship` accepts the PA-FGRS mixture.

### Fixed

- The moment fitters again reject personalised or onset-pinned bounds.
- Negative or non-integer `burn_in`, non-finite `tol` and non-positive
  `max_rounds` are rejected; PA validates bounds and covariance.
- Duplicate `phen_names`, a supplied role `g`, duplicate roles in `fam_vec`
  and out-of-range prevalences are rejected.

## 0.3.0 — 2026-07-31

### Changed (breaking)

- The supported API became the lean estimation core. Moved to the
  unsupported checkout-only `research/` package: the register pipeline (since
  re-added as `ltpred.pipeline`), `fit_genetic_correlation`,
  `fit_genetic_correlation_decay`, `fit_genetic_factor`, `fit_nurture`, the
  significance tests, MCEM variance components
  (`fit_variance_components_mcem`), and the sex-limited and nurture covariance
  builders.
- Removed: `liability_sensitivity`, `convert_observed_to_liability_scale`
  (use `observed_to_liability_h2`), the gencov/rg liability-scale converters,
  `tnorm_moments`, `tnorm_mixture_conditional`, `truncated_normal_cdf`,
  `extract_pedigrees`, the `construct_covmat` dispatcher, and the public
  `estimate_liability_single/_pa/_multi` (use `estimate_liability`).
- Signatures: fitters take `sampling=`; `fit_variance_components` drops
  `method=`; `liability_r2_from_z` subtracts the null contribution by
  default; `aalen_johansen_cip` drops `n_boot`/`seed`; `convert_age_to_thresh`
  and `convert_liability_to_aoo` drop `dist=`; result classes drop unused
  fields; singular Gibbs covariances are rejected; `tetrachoric_matrix` warns
  on non-PSD output.

### Fixed

- Aalen–Johansen variance uses the finite-risk-set `cmprsk::cuminc`
  recurrence. Moment fitting preserves exact A/C/M kernels.

## 0.2.0 — 2026-07-29

- Added sex-limited covariance (now in `research/`). The multi-trait
  dispatcher rejects nonzero `c2`/`m2` instead of dropping them.

## 0.1.0 — 2026-07-22

First tagged release: a Python implementation of the liability-threshold
genetic-liability estimators, ported from the R package
[LTFHPlus](https://github.com/EmilMiP/LTFHPlus).

- LT-FH, LT-FH++ and ADuLT from shared threshold/covariance machinery; the
  PA-only PA-FGRS censoring mixture.
- Gibbs (Numba JIT, batch-means convergence) and Pearson–Aitken engines;
  object and array APIs.
- Role-based and arbitrary-pedigree covariance, C/M shared environment,
  threshold builders, Kaplan–Meier and Aalen–Johansen CIPs, pedigree
  discovery.
- `fit_heritability`, `fit_variance_components`, `bootstrap_fit`,
  liability-scale transformations and tetrachoric diagnostics.
