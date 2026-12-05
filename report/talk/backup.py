"""Editable backup tables drawn from the archived LTpred benchmark results."""

import csv
from pathlib import Path


BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


def add_backup(d):
    d.section("Backup")
    with (BENCHMARKS / "bench_ascertainment.csv").open(newline="") as src:
        rows = {r["scheme"]: r for r in csv.DictReader(src) if r["arm"] == "ipw"}
    population, enriched = rows["population"], rows["case_control"]
    s = d.content(
        "Sampling families changes the heritability estimate",
        sub="Table 3. Five simulated cohorts of 3,000 families per design. True h² = 0.50.",
        link="Because the score uses heritability as an input, its estimation needs a sampling design.",
        band="Fit independent families with one common binary threshold per trait.",
        source="LTpred benchmarks/bench_ascertainment.csv, arm ipw (RESULTS §29, Table 29.5).",
        evidence="simulation",
        key_points=[
            "The example uses the Gibbs-augmented Haseman–Elston heritability fitter.",
            "Known inclusion probabilities recover the mix of family types in the population.",
        ],
        notes=(
            "The population prevalence is 5%. To obtain 50% affected probands, the "
            "simulation keeps every case family and about one in nineteen control "
            "families. The weighted fit gives these families weights of 1 and 19. "
            "The unweighted counterexample deliberately disables the population "
            "case-rate check. The supported population fit would reject this mismatch. "
            "The displayed SD measures variation across five simulated cohorts. "
            "For moment fits, the reported internal Monte Carlo error only describes "
            "numerical variation. Use a family-cluster bootstrap for sampling uncertainty. "
            "Deterministic pairwise fits provide family-cluster sandwich SEs for "
            "identifiable interior estimates. The single- and multi-trait pairwise fitters "
            "can separate additive, full-sib and spousal covariance when the observed "
            "relationships distinguish them. Every fitted family must be independent "
            "and non-overlapping. Every inclusion probability must be known and positive "
            "to use inverse-probability weights. See docs/inference.md."
        ),
    )
    top, _ = d.body_box(sub=True, band=True)
    measures = [
        ("Population sample", population, "fitted_mean", "sd"),
        ("50% cases, selection ignored", enriched, "unweighted_mean", "unweighted_sd"),
        ("50% cases, inverse-probability weights", enriched, "fitted_mean", "sd"),
    ]
    d.table(
        s, d.mx, top + 0.14, d.cw,
        [["Family sample and analysis", "Mean fitted h²", "Across-cohort SD"]]
        + [[label, f"{float(row[mean]):.3f}", f"{float(row[sd]):.3f}"]
           for label, row, mean, sd in measures],
        col_w=[d.cw * 0.52, d.cw * 0.23, d.cw * 0.25],
        row_h=0.64, size=19, align={1: "c", 2: "c"},
        colors={(3, 1): d.look["accent"]},
    )
    d.text(
        s, d.mx, top + 2.95, d.cw, 0.65,
        "LTpred fits genetic and environmental components by moments or pairwise likelihood.",
        size=18, name="Caption",
    )

    with (BENCHMARKS / "bench_population_scale.csv").open(newline="") as src:
        register = [r for r in csv.DictReader(src) if r["arm"] == "register"]
    s = d.content(
        "Scoring 200,000 probands took 28 seconds",
        sub="Table 4. Two-generation registers scored with personalised onset thresholds.",
        link="Once the parameters are available, we can time the register workflow itself.",
        band="Apple M2 Pro with four Numba threads and one BLAS thread.",
        source="LTpred v0.7.4 · benchmarks/bench_population_scale.csv (RESULTS §36).",
        evidence="timing",
        key_points=[
            "Each row times one warmed call from trio records through scoring.",
            "The largest simulated register contained 400,206 people, of whom 200,000 were scored.",
        ],
        notes=(
            "Each founder couple has one to three children. The register driver "
            "assembled family records and scored children with deterministic "
            "Pearson–Aitken, pinned onsets and a maximum search degree of two. "
            "The run warmed 64 probands before each timed call and excluded data "
            "simulation. Peak resident memory is the process high-water mark, "
            "including Python, Numba, input arrays and preceding calls. There was "
            "one timed call per size, so there is no repeat-based timing interval. "
            "Run 20260928T185631.367726Z-bench_population_scale-95599 used "
            "LTpred 0.7.4 on macOS, commit ed05a87d. One-minute load was 5.08 "
            "before the campaign and 8.42 after. Larger or deeper pedigrees can "
            "change the cost per proband."
        ),
    )
    top, _ = d.body_box(sub=True, band=True)
    d.table(
        s, d.mx, top + 0.14, d.cw,
        [["Probands scored", "Wall time", "Per proband", "Peak memory"]]
        + [[f"{int(row['n']):,}", f"{float(row['seconds']):.1f} s",
            f"{float(row['ms_per_proband']):.3f} ms",
            f"{float(row['peak_rss_mib']):.0f} MiB"] for row in register],
        col_w=[d.cw * 0.28, d.cw * 0.20, d.cw * 0.26, d.cw * 0.26],
        row_h=0.72, size=20, align={1: "c", 2: "c", 3: "c"},
        colors={(len(register), 1): d.look["accent"]},
    )
    d.text(s, d.mx, top + 3.20, d.cw, 0.55,
           "One timed run per size after warm-up. Times exclude data simulation.",
           size=18, name="Caption")
