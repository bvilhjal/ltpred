# Technical report

`ltpred_methods.pdf` gives the detailed derivation for v0.8.2 (11 November 2026)
for colleagues who already know GWAS, pedigree `h²` and Falconer's threshold model.
The benchmark tables retain the historical v0.7.4 evidence snapshot and have
not been rerun for the methods corrections.
`ltpred_methods.tex`
and `efficient_inference.tex` are its source; the six tables it `\input`s from
`paper/tables/` are static LaTeX snapshots of committed benchmark CSVs. What
the note covers, and how it relates to the user documentation, is on the
documentation site's [model reference](../docs/algorithm.md#methods-report).

Rebuild (requires [Tectonic](https://tectonic-typesetting.github.io/)), then
run the evidence check (requires `pypdf>=4`), which binds the release-defining
rows to the committed artifacts and rejects a report source or included table newer than the tracked
PDF:

```bash
cd report
tectonic -X compile ltpred_methods.tex
cd ..
python scripts/check_evidence.py
```

The PDF is tracked as repository documentation and omitted from the source
distribution.

## Overview report

[From family records to genetic liability](ltpred_overview.pdf) (revision 4)
places LTpred in the liability-threshold and family-history GWAS literature,
summarises the underlying covariance model, exact reductions, inference engines
and pairwise composite-likelihood fitters, presents the scoring and fitting
contracts, walks through the worked three-generation register analysis, and
reports computational scaling, engine agreement, association and
cohort-confounding evidence, calibration and onset-encoding sensitivity, and
variance-component fitting under population and ascertained sampling. The
[LaTeX source](ltpred_overview.tex) uses seven deterministic figures and
generated macros (`tables/overview_numbers.tex`) from the saved evidence.
Rebuild from the repository root with NumPy, SciPy, Matplotlib and Tectonic
installed.

```bash
python report/overview_figures.py
(cd report && tectonic -X compile ltpred_overview.tex)
```

Use the `[fast,sim]` environment to rerun the worked example. The incidence
curve comes from independent simulated follow-up that ends before the target
register begins. The JSON records the run ID, source commit, script hash,
seed, versions and thread settings.

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=4 PYTHONPATH=. python report/overview_demo.py \
  --output /tmp/ltpred-overview-demo.json
```

Omitting `--output` updates `evidence/overview_demo.json`. To repeat the
installation measurement and write `evidence/overview_install.json`, run
`sh report/overview_install.sh python3` with access to the dependency index.
It installs a `git archive HEAD` snapshot in two fresh environments. The
test suite runs from the archived source.

The retained benchmark CSVs are described in [RESULTS.md](../benchmarks/RESULTS.md).
The integrated association panel and the two-generation register timing have
run IDs `20260914T082836.218513Z-bench_ltfhpp_personalization-47698` and
`20260928T185631.367726Z-bench_population_scale-95599` in the
[run manifest](../benchmarks/run_manifest.jsonl). Earlier campaigns are
identified by the versions in the ledger and the stored CSVs.
