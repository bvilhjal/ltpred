# LTpred methods seminar

The [PowerPoint talk](talk/LTpred_methods_talk.pptx) and [slide PDF](talk/LTpred_methods_talk.pdf)
use two families to explain the score, the inference engines and the evidence
for association mapping. Revision 1 covers LTpred 0.8.3 in 13 main slides and
two backup slides on fitting and scaling. The [speaker notes](talk/LTpred_methods_talk_notes.md)
give the sources. The [worked example](talk/worked_example.py) checks the public
Python API against an exact Gaussian calculation.

Run `python report/talk/build_deck.py --pdf --previews` from the checkout to
regenerate the talk. The builder uses python-pptx, Pillow, lxml, fontTools,
Matplotlib, NumPy and SciPy. PDF and slide previews use LibreOffice and
Poppler. Changing an equation also requires Tectonic.

# Technical report

`ltpred_methods.pdf` gives the detailed derivation for v0.8.3 (4 December 2026)
for colleagues who already know GWAS, pedigree `h²` and Falconer's threshold model.
Its Figure 1 maps the notes: how records, incidence and covariance become a
score, and the separate data contract for fitting. The benchmark tables
summarize archived campaigns, including the comparison of v0.6.0 and v0.6.1
runtime and memory.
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

[From family records to genetic liability](ltpred_overview.pdf) (revision 5)
explains why and how to use LTpred: the liability-threshold intuition, the
model and inference engines, the scoring and fitting contracts, a worked
three-generation register analysis, and the speed, association, calibration
and fitting evidence. The [LaTeX source](ltpred_overview.tex) uses seven
deterministic figures and generated macros (`tables/overview_numbers.tex`)
from the saved evidence. Its measurements are from v0.8.2; rerunning the worked
example at v0.8.3 reproduced every score summary, and only timings changed.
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
