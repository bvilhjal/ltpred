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

`ltpred_overview.pdf` is a six-page overview for prospective users: what the
package computes, installation, speed against the R implementations, a worked
register analysis and the main simulation results. Every number comes from
`tables/overview_numbers.tex`, which `overview_figures.py` writes from the
committed benchmark CSVs and the two files in `evidence/`. Rebuild from the
repository root:

```bash
sh report/overview_install.sh python3        # evidence/overview_install.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMBA_NUM_THREADS=4 python report/overview_demo.py   # needs ltpred[fast,sim]
python report/overview_figures.py            # figures/overview_*.pdf, tables/overview_numbers.tex
cd report && tectonic -X compile ltpred_overview.tex
```
