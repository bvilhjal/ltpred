# LTpred methods seminar

The [PowerPoint talk](talk/LTpred_methods_talk.pptx) and [slide PDF](talk/LTpred_methods_talk.pdf)
follow two families from their records to a score, then show the report's own
figures for solver agreement, speed, association signal and prediction, and the
published real-data results. Revision 5 (20 December 2026) covers LTpred 0.8.5 in 21 slides between
the cover and the closing slide, with eight backup slides. The
[speaker notes](talk/LTpred_methods_talk_notes.md) give the sources. The [worked example](talk/worked_example.py) checks posterior
means and variances from the public Python API against exact Gaussian conditioning.

Run `python report/talk/build_deck.py --pdf --previews` from the checkout to
regenerate the talk. The builder uses python-pptx, Pillow, lxml, fontTools,
Matplotlib, NumPy, SciPy and PyMuPDF. It crops the result panels from
`figures/overview_*.pdf` and reads the numbers from
`tables/overview_numbers.tex`, so rebuild the talk after regenerating the
figures. PDF and slide previews use LibreOffice and Poppler. Changing an
equation also requires Tectonic.

# Technical report

[The methods report](ltpred_methods.pdf) for LTpred v0.8.6 (22 December 2026)
derives the score and the fitting equations for colleagues who already know GWAS, pedigree `h²` and Falconer's threshold model.
Its Figure 1 maps the report: how records, incidence and covariance become a
score, and the separate data contract for fitting. Figure 2 takes one family
through the estimand. The evidence section is led by five figures shared with
the overview report (`figures/overview_*.pdf`), and Appendix A holds the
benchmark tables, including the archived v0.6.0 and v0.6.1 timing comparison.
`ltpred_methods.tex`
and `efficient_inference.tex` are its source; the six tables it `\input`s from
`paper/tables/` are static LaTeX snapshots of committed benchmark CSVs, and
`tables/overview_numbers.tex` supplies the numbers quoted with the figures.
Regenerate the figures (see below) before rebuilding if their evidence changed. What
the report covers, and how it relates to the user documentation, is on the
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

[From family records to genetic liability](ltpred_overview.pdf) (revision 11,
20 December 2026)
explains why and how to use LTpred: the liability-threshold intuition, the
model and inference engines, the scoring and fitting contracts, a worked
four-generation register analysis, and the speed, association, calibration
and fitting evidence. The [LaTeX source](ltpred_overview.tex) uses seven
deterministic plots and generated macros (`tables/overview_numbers.tex`)
from saved evidence. The plots are drawn at their printed size (183 mm wide,
Arial, 5 to 7 pt lettering) and included unscaled. The report describes LTpred v0.8.5. Figure 4a uses the 6 December 2026
single-thread comparison with LTFGRS 1.2.0 and LTFHPlus 2.2.0
(`benchmarks/bench_ltfhplus_compare_1thread_20261206.csv`). Figure 4b uses
the v0.4.0 scaling grid. The worked example and its timings come from the
v0.8.2 archive. The benchmark ledger records each run's version and settings.
Rebuild from the repository root with NumPy, SciPy, Matplotlib and Tectonic
installed.

```bash
python report/overview_figures.py
(cd report && tectonic -X compile ltpred_overview.tex)
```

`python report/figure_proofs.py report/figures/overview_speed.pdf <outdir>`
renders print-size, greyscale and deuteranopia proofs of one figure for the
label and contrast checks; it needs the publication-figure kit's `figkit.py`.

Use the `[fast,sim]` environment to rerun the worked example. The incidence
curve comes from independent simulated follow-up that ends before the target
register begins. The JSON records the run ID, source commit, script hash,
seed, versions and thread settings. The archived run used package commit
`07e0e24` and the script preserved at `1cd992c:report/overview_demo.py`
(the file matches the recorded SHA-256). Its `generations` field counted
three descendant generations. New runs count all four, including founders.
The current script sets zero
incidence at birth and the prediction search excludes later births.
Replaying the example preserves the printed results and all decile counts.
The archived timings still describe the original run.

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

## Fixed-cohort check

[Table 5.2](../benchmarks/RESULTS.md#5-heritability-fitting-bench_fit_heritabilitypy)
asks how much an estimate moves when only the random seed changes.
[The record](evidence/fixed_cohort.json) contains the seed-level estimates,
the pairwise fit, the source hashes and the Python environment for v0.8.5.
Run the following from the repository root in an editable installation.
Each command writes the same CSV, so save the first result before continuing.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMBA_NUM_THREADS=1
scratch=$(mktemp -d)
python benchmarks/bench_fit_heritability.py --fixed-cohort --prev .01
mv benchmarks/bench_fit_heritability_fixed.csv "$scratch/ltpred-fixed-01.csv"
python benchmarks/bench_fit_heritability.py --fixed-cohort --prev .10
mv benchmarks/bench_fit_heritability_fixed.csv "$scratch/ltpred-fixed-10.csv"
~~~

For the deterministic comparison, pass the same families to the additive
model. Its standard error measures uncertainty across independent families.

~~~python
from ltpred import fit_pairwise, simulate_under_LTM_single

for k in (0.01, 0.10):
    sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"],
                                    h2=0.2, pop_prev=k, n_sim=3000, seed=100)
    fit = fit_pairwise(sim.families, components=("A",), sampling="population")
    print(k, fit.components["A"], fit.se["A"])
~~~

The [19 December timings](evidence/review_timings.json) describe individual
optimisations measured on a shared host. [Table 38.1](../benchmarks/RESULTS.md#38-which-changes-saved-time)
gives the baseline, workload and pairing for each measurement. Figure 4
retains the original experiments and their version labels.
