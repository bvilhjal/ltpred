# ltpred benchmark manifest

One question per entry: what the script answers, what it estimates, what it
writes, and what is currently wrong or missing. `RESULTS.md` remains the
evidence ledger; this file is the index a reader uses to find the script
behind a claim and to see the gaps before quoting a number.

Status column: **ok** = no open issue found in the 2026-12-06 review;
**gap** = a known defect or missing piece, described in the last column.
The commands and limits of the historical runs are summarised below.

## Finding the exact run

We could link 18 of 37 CSVs to recorded commands and environments.
Ten have a clean source revision. Eight more have surviving run records
or scripts with identical output bytes, but a less complete source history.

**Table 1. Clean runs.** Each link gives the command, source revision,
environment and thread settings from [the run manifest](run_manifest.jsonl).
A null setting means the variable was unset. The evidence checker matches
both the filename and SHA-256.

| File | Revision | Record |
|---|---|---|
| `bench_pairwise_recovery.csv` | `b6065ff` | [line 5](run_manifest.jsonl#L5) |
| `bench_cip_estimation.csv` | `7485a93` | [line 6](run_manifest.jsonl#L6) |
| `bench_ltfhpp_personalization.csv` | `69028af` | [line 7](run_manifest.jsonl#L7) |
| `bench_fh_prediction.csv` | `69028af` | [line 8](run_manifest.jsonl#L8) |
| `bench_pafgrs_mixture.csv` | `69028af` | [line 9](run_manifest.jsonl#L9) |
| `bench_register_pipeline.csv` | `5b42b13` | [line 13](run_manifest.jsonl#L13) |
| `bench_pedigree_inference.csv` | `5b42b13` | [line 14](run_manifest.jsonl#L14) |
| `bench_personalised_compare.csv` | `62f29fd` | [line 15](run_manifest.jsonl#L15) |
| `bench_quadrature.csv` | `a2039c7` | [line 16](run_manifest.jsonl#L16) |
| `bench_population_scale.csv` | `ed05a87` | [line 17](run_manifest.jsonl#L17) |

**Table 2. Other matching outputs.** The first two records survive in Git
history. Both recorded edits on top of `29c83fd`, so that commit alone
cannot reproduce them. For the other six files we matched the outputs of
the 6 December runs byte for byte. Those scripts used
free-threaded Python 3.14.6 with BLAS and OpenMP limited to one thread.
The December scripts live in the review workspace. The command column
gives the driver arguments there, omitting output destinations.

| CSV | Command after `python benchmarks/` | Record or run settings |
|---|---|---|
| `bench_sex_limitation.csv` | `bench_sex_limitation.py` | [31 July, line 22](https://github.com/bvilhjal/ltpred/blob/35871852dd2c671d32b96e5d63e43277863a4adb/benchmarks/run_manifest.jsonl#L22) |
| `bench_nurture.csv` | `bench_nurture.py` | [31 July, line 23](https://github.com/bvilhjal/ltpred/blob/35871852dd2c671d32b96e5d63e43277863a4adb/benchmarks/run_manifest.jsonl#L23) |
| `bench_accuracy_gibbsspread_20261206.csv` | `bench_accuracy.py --structures parents parents+sibs extended --h2 0.5 --prev 0.05 --reps 5` | 4 Numba threads |
| `bench_flip_checks.csv` | `bench_flip_checks.py --reps 3` | 4 Numba threads |
| `bench_gwas_power_10reps_20261206.csv` | `bench_gwas_power.py --reps 10 --seed 1` | 4 Numba threads |
| `bench_personalised_compare_ltfgrs120_20261206.csv` | `bench_personalised_compare.py --reps 3 --workers 1` | 4 Numba threads |
| `bench_ltfhplus_compare_1thread_20261206_oldcontract.csv` | `bench_ltfhplus_compare.py --reps 12 --workers 1` | 8-family warm-up, one thread |
| `bench_ltfhplus_compare_1thread_20261206.csv` | `bench_ltfhplus_compare.py --reps 12 --workers 1` | full warm-up, one thread |

**Table 3. Files lacking a matching run record.** The revisions below
identify the **file bytes**, not the source tree used to run a benchmark.
[Table 0.1](RESULTS.md) gives the campaign environments. For the R locks
use the recorded version and thread columns. A current default command
cannot recover unrecorded historical settings.

| Last file change | CSVs |
|---|---|
| `1684fc5` | `bench_accuracy.csv`, `bench_aod_decay.csv`, `bench_ascertainment.csv`, `bench_confounding.csv`, `bench_couple_env.csv`, `bench_fit_heritability.csv`, `bench_genetic_correlation.csv`, `bench_gwas_power.csv`, `bench_liability_scale.csv`, `bench_pa_robustness.csv`, `bench_scaling.csv`, `bench_shared_env.csv`, `bench_tetrachoric.csv`, `bench_variance_components.csv` |
| `e230eba` | `bench_ltfhplus_compare.csv`, `bench_ltfhplus_compare_1thread.csv`, `bench_pgs_comparison.csv` |
| `5a7bf43` | `bench_ascertainment_h2null.csv` (settings in §29) |
| `93b1878` | `bench_calibration.csv` |

## Score accuracy, calibration and robustness

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_accuracy.py` | How closely do PA and Gibbs agree? | corr/slope/RMSE against true `g`, paired correlation gaps, eff-N proxy | `bench_accuracy.csv`, `bench_accuracy_gibbsspread_20261206.csv` | §1 | ok | The PA–Gibbs gap is 56–59% of the Gibbs–Gibbs gap. Exact PA would give ≈0.50 on the 1 − corr scale (≈0.71 for RMSE) under centred, independent, equal-variance Gibbs errors uncorrelated with the target. Table 1.2 gives paired SEs. |
| `bench_calibration.py` | Is the score calibrated, and what does a wrong h² do? | calibration slope/intercept, decile curve | `bench_calibration.csv` | §12 | gap | Correlation with truth cannot establish that ranks are unchanged |
| `bench_pa_robustness.py` | Does PA–Gibbs agreement survive stressful pedigrees? | corr(PA, Gibbs) per seed; fold-order spread | `bench_pa_robustness.csv` | §14 | ok | 3 seeds by default; single-seed SE now NaN rather than 0.0 |
| `bench_pafgrs_mixture.py` | Does the PA-FGRS censoring mixture help? | paired Δcorr and Δslope vs no-mixture | `bench_pafgrs_mixture.csv` | §16 | gap | Gibbs cross-check reuses one sampler seed in every replicate |
| `bench_misspecification.py` | What do model violations cost? | corr and slope vs true `g` per violation | stdout only | §18 | gap | The archived log gives means and SEs only. |

## GWAS association gains

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_gwas_power.py` | Does LT-FH raise association power over case/control? | causal-SNP NCP ratio, power, λ_GC; independent SNPs only | `bench_gwas_power.csv` | §4 | gap | Rerun 2026-12-06 at 10 replicates (`bench_gwas_power_10reps_20261206.csv`): NCP ratio 1.492 ± 0.016 (95% CI [1.456, 1.529]) against the committed 1.469 ± 0.040, gate C1 passed. The artifact records no seed, thread count or package versions, and its schema is pinned by `scripts/check_evidence.py` and `paper/tables/gwas_power.tex`; not a real-LD or related-sample analysis |
| `bench_ltfhpp_personalization.py` | Do personalised LT-FH++ bounds add NCP beyond ADuLT? | NCP ratio, paired increment, calibration | `bench_ltfhpp_personalization.csv` | §15 | gap | PA/Gibbs agreement rests on 2 replicates × 300 probands |
| `bench_confounding.py` | Do cohort-aware thresholds control λ_GC? | stratified-null λ_GC under a prevalence trend | `bench_confounding.csv` | §13 | ok | 3 replicates; single-replicate SE now NaN |
| `bench_pgs_comparison.py` | Are PGS and family history complementary? | test R² against held-out `g` | `bench_pgs_comparison.csv` | §28 | gap | The joint OLS uses simulated true `g` in the other test folds to predict the held-out fold. This cross-fitted R² requires training labels unavailable in practice and gives no upper bound. PGS uses marginal Z by default or ldpred3 on request. |

## Fitting h² and variance components

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_fit_heritability.py` | Is `fit_heritability` unbiased and precise? | bias, empirical SD, MC SE ratio | `bench_fit_heritability.csv`, `bench_fit_heritability_fixed.csv` with `--fixed-cohort` | §5 | gap | Table 5.2 checks seed variation on two fixed cohorts. Rare-trait bias across cohorts remains unmeasured. |
| `bench_variance_components.py` | Are A and C recovered? | bias, SD, boundary behaviour | `bench_variance_components.csv` | §6 | gap | Boundary reported as mean ± SD without an interval |
| `bench_pairwise_recovery.py` | Does `fit_pairwise` recover A/C/M with honest SEs? | bias, SE/SD, coverage, pinned fraction | `bench_pairwise_recovery.csv` | §32 | ok | Table 32.2 accounts for shared seeds across the archived sizes. New runs draw separate streams per size and replicate, record `n_finite_se` and can save the fits. |
| `bench_pairwise_multi.py` | Does the joint pairwise model recover h²/rg/re? | bias, coverage, nulls | `--output` JSON capsule | §33 | gap | Failed fits are excluded from the means (informative censoring); capsule manifests hash sources but no artifacts |
| `bench_shared_env.py` | Is modelling C worth it? | paired gain vs additive-only, oracle A+C | `bench_shared_env.csv` | §8 | gap | 4 replicates by default |
| `bench_couple_env.py` | Is M recovered, and what does omitting C cost? | bias, SD | `bench_couple_env.csv` | §9 | gap | The C-vs-M contrast uses two different cohorts (unpaired) |
| `bench_ascertainment.py` | What do the fitters return on selected samples? | fitted h² per scheme; IPW recovery | `bench_ascertainment*.csv` | §29 | gap | Guard-specificity and convergence cells run one cohort each |
| `bench_inference_calibration.py` | Are null p-values uniform and intervals honest? | Type-I error, coverage (Clopper–Pearson) | stdout, optional `--out` CSV | §17 | gap | Historical rows unavailable. Use `--out` to retain seeds and outcomes. Only 25 datasets per panel. |

## Research-model fits

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_genetic_correlation.py` | Is r_g recovered, including the null? | bias, SD, factor loadings, SRMR | `bench_genetic_correlation.csv` | §7, §11 | gap | The factor-number contrast is not a calibrated test |
| `bench_aod_decay.py` | Does onset-age-dependent r_g fit? | bias, SD, nulls | `bench_aod_decay.csv` | §25 | gap | Headline cells use 2–3 replicates |
| `bench_covariance_extensions.py` | Sex in Σ vs sex in thresholds; cost of ignoring nurture | paired contrasts with t-CI | `bench_sex_limitation.csv`, `bench_nurture.csv` | §26, §27 | ok | Single-replicate CI half-width now NaN rather than 0.0 |

## End-to-end pipelines and input handling

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_cip_estimation.py` | Are CIPs recovered and do they feed scores? | curve recovery, end-to-end slope/corr | `bench_cip_estimation.csv` | §19 | gap | No SE or CI anywhere; parts 1–3 are single cohorts |
| `bench_tetrachoric.py` | Do tetrachoric correlations recover h²·A? | rho vs true latent correlation | `bench_tetrachoric.csv` | §22 | gap | Tetrachoric (20,000 families) and `fit_heritability` (4,000) are unequal-sample arms |
| `bench_liability_scale.py` | Are observed ↔ liability transformations right? | probit residual variance, Lee factor | `bench_liability_scale.csv` | §23 | gap | One table mixes three scales; route (c) is labelled differently in RESULTS.md |
| `bench_pedigree_inference.py` | Is extracted kinship exact, and does degree 3 beat named roles? | exactness, paired corr contrast, throughput | `bench_pedigree_inference.csv` | §20 | gap | Throughput is a single un-repeated run |
| `bench_register_pipeline.py` | Does the register pipeline work end to end? | accuracy, calibration, leakage, throughput | `bench_register_pipeline.csv` | §21 | gap | Throughput is one call; RESULTS.md claims a BLAS pin the script neither sets nor records |
| `bench_fh_prediction.py` | Classic vs personalised bounds, ADuLT, onset encodings | corr vs true `g`, eff-N ratios | `bench_fh_prediction.csv` | §3, §10 | gap | Panel (e)'s PA/Gibbs agreement comes from replicate 0 only yet is quoted as a headline |

## Cross-package and computational

| Script | Question | Estimand and metric | Artifact | RESULTS | Status | Note |
|---|---|---|---|---|---|---|
| `bench_ltfhplus_compare.py` | Do ltpred's engines reproduce the official R packages, and at what cost? | corr/RMSE vs LTFHPlus and LTFGRS; warm times; isolated peak RSS | `bench_ltfhplus_compare*.csv` | §30 | gap | Rerun 2026-12-06 against LTFGRS 1.2.0 with a seeded Gibbs arm (gated on ≥ 1.2.0): gates A1–A3 pass. Every arm now warms up on the full family set and records the first call separately; the committed §30 artifacts predate both that contract and the v0.8.x tree, so rerunning the committed design does not reproduce their folds |
| `bench_personalised_compare.py` | Do the personalised and mixture paths match R? | corr/RMSE, ms/family, peak RSS | `bench_personalised_compare.csv` | §34 | gap | Rerun 2026-12-06 against LTFGRS 1.2.0 (`bench_personalised_compare_ltfgrs120_20261206.csv`): gate A4 passes and the locks are unchanged, because 1.2.0's pinned-row mixture fix is inert where `K_i = K_pop`. Same warm-up contract as §30; the environment is now written on every row, not only on a trailing meta row |
| `bench_scaling.py` | How do PA and Gibbs scale? | median wall time and IQR at a stated thread count | `bench_scaling.csv` | §2 | gap | Threads recorded but not pinned; no load record; no same-revision noise pair; the array arm is pre-assembled so its ratio to the object arm is not end-to-end |
| `bench_quadrature.py` | How close is quadrature to PA and Gibbs? | corr/RMSE, ms/family | `bench_quadrature.csv` | §35 | ok | Printed per-cell RMSE used to report the first cell's row; fixed |
| `bench_population_scale.py` | What is cohort-scale throughput? | probands/s, array rows/s, peak RSS | `bench_population_scale.csv` | §36 | gap | One measurement per size; the array arm's RSS inherits the register arm's peak |
| `bench_time_memory.py` | Did a change alter runtime or memory? | first-call and warm time, process RSS, allocation peaks | JSON capsule (`--output`) | §31, §31a | gap | No capsule after v0.7.1; the review probes in §38 cover selected workloads only |
| `bench_flip_checks.py` | Can these benchmarks fail? | intact vs degraded metric per check | `bench_flip_checks.csv` | — | ok | Added 2026-12-06: four degradations the suite must flag; three replicates flagged 12/12. The degradations are coarse (NCP ratio → 0, calibration slope +1.2), so they prove the metrics are wired to the right quantities, not that the suite is finely calibrated |

## Not benchmarked here

- **Real data and real LD.** Every claim above is a simulation claim. The
  HAPNEST real-LD path exists but has never produced an artifact, and no
  real cohort is held out under a frozen plan.
- **Related-sample mixed-model GWAS.** The association benchmarks use
  independent SNPs and a marginal score statistic.
- **The pinned evidence checker.** `scripts/check_evidence.py` binds only
  part of `RESULTS.md`; the headline table and several section bodies are
  transcribed by hand and unbound.
