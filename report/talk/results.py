"""Build the three results slides from the retained simulations and the published study."""

import csv
from math import sqrt
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


BENCHMARKS = Path(__file__).resolve().parents[2] / "benchmarks"


def _read_csv(filename):
    with (BENCHMARKS / filename).open(newline="", encoding="utf-8") as source:
        return list(csv.DictReader(source))


def add_results(d):
    quadrature = _read_csv("bench_quadrature.csv")
    rows = []
    for engine, name, color in [("pa", "Pearson–Aitken", d.look["accent"]),
                                ("gibbs", "Gibbs", d.look["gray"])]:
        errors = [float(r["rmse"]) for r in quadrature if r["engine"] == engine + "_vs_quadrature"]
        avg = mean(errors)
        se = stdev(errors) / sqrt(len(errors))
        rows.append((name, avg, avg - se, avg + se, color))

    s = d.content(
        "Both solvers agree closely with quadrature",
        beat="result", evidence="simulation", kicker="Numerical validation",
        link="So we can check the estimated genetic liability against a numerical reference on the same families.",
        sub="Figure 5. Error in the posterior mean for simulated nuclear families",
        source="LTpred v0.7.4 · bench_quadrature.csv · benchmark 35",
        band="In each of 54 comparisons, all three solvers scored the same 200 families.",
        key_points=["Zero means agreement with the quadrature reference.",
                    "Intervals show one standard error across the 54 benchmark cells."],
        notes="Each point is the mean of 54 within-cell root mean square errors (RMSE). "
              "There were three nuclear structures, three disease prevalences (1%, 5% and 20%), "
              "two case encodings and three simulation seeds, with 200 families per cell and "
              "h² = 0.5. Cases had either a one-sided interval or a point at the lifetime threshold. "
              "The interval describes dispersion of the mean across design cells. "
              "Quadrature supplies a numerical reference for additive families with unrelated, "
              "noninbred parents. Gibbs ran with 25,000 requested draws, burn-in 800 and tolerance 0.03. "
              "Its discrepancy includes Monte Carlo variation at those settings. Run "
              "20260928T183633.280104Z-bench_quadrature-93182 used an Apple M2 Pro, four Numba threads "
              "and single-threaded BLAS. 8.00",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.forest(s, d.mx, top + 0.72, d.cw, rows,
             ref=0, ref_label="Exact agreement", xlim=(0, 0.004),
             ticks=[0, 0.001, 0.002, 0.003, 0.004], fmt="{:.5f}", label_w=2.35,
             value_w=3.7, row_h=0.88, size=20, axis_label="RMSE in liability units (mean ± 1 SE)")

    integrated = [r for r in _read_csv("bench_ltfhpp_personalization.csv")
                  if r["scenario"] == "integrated_age_sex_cohort"]
    adult, classic, full = "ADuLT (no family history)", "LT-FH (single K)", "LT-FH++ (full CIP)"
    rows = []
    for key, name, color in [(adult, "ADuLT", d.look["gray"]), (classic, "LT-FH", d.look["gray"]),
                             (full, "LT-FH++", d.look["accent"])]:
        values = [float(r["effN_vs_cc_adjusted"]) for r in integrated
                  if r["row_type"] == "replicate" and r["phenotype"] == key]
        avg = mean(values)
        half_width = t.ppf(0.975, len(values) - 1) * stdev(values) / sqrt(len(values))
        rows.append((name, avg, avg - half_width, avg + half_width, color))

    paired = next(r for r in integrated if r["contrast_left"] == adult and r["contrast_right"] == full)
    delta = float(paired["delta_effN_vs_cc_adjusted"])
    hw = float(paired["delta_effN_vs_cc_adjusted_ci95"])
    s = d.content(
        "Relatives strengthen the association signal",
        beat="result", evidence="simulation", kicker="Association",
        link="Because the solvers give similar scores, we can ask what information changes the association signal.",
        sub="Figure 6. Causal-SNP signal in 10 simulated cohorts of 4,000 probands each",
        source="LTpred v0.6.2 · bench_ltfhpp_personalization.csv · benchmark 15",
        band=f"Adding relatives raised ADuLT’s ratio by {delta:.3f} (paired 95% CI {delta-hw:.3f}–{delta+hw:.3f}).",
        key_points=["Each cohort contributed 4,000 probands, 1,200 independent SNPs and 30 causal SNPs.",
                    "ADuLT and LT-FH++ used identical age-, sex- and cohort-specific bounds for the proband."],
        notes="The outcome is the causal-SNP noncentrality ratio. Within each replicate we subtract one "
              "from the mean causal-SNP chi-square for each phenotype and divide by the corresponding "
              "case/control quantity. Sex and birth year enter the association model. The plot gives "
              "means and t-based 95% confidence intervals across ten independent replicates. Each "
              "cohort included 25% cases and two parents plus two siblings per family. The band compares "
              "the two scores within the same cohort before taking the interval. This simulation measures "
              "signal at independent causal SNPs. 9.15",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.forest(s, d.mx, top + 0.59, d.cw, rows,
             ref=1.0, ref_label="Case/control", xlim=(1.00, 1.22),
             ticks=[1.0, 1.05, 1.10, 1.15, 1.20], fmt="{:.3f}", label_w=2.0,
             value_w=3.4, row_h=0.76, size=20, axis_label="Causal-SNP noncentrality ratio (95% CI)")

    s = d.content(
        "Discovery gains differed by outcome",
        beat="result", evidence="published", kicker="Real data",
        link="But when disease, age at diagnosis and family histories are observed, the size of the gain can change.",
        sub="Table 2. Independent genome-wide significant associations in two published GWAS",
        source="Pedersen et al., American Journal of Human Genetics, 2022 · doi.org/10.1016/j.ajhg.2022.01.009",
        band="All three found zero significant loci for depression and schizophrenia.",
        key_points=["Compare methods within each outcome.",
                    "The original LT-FH++ study ran these GWAS with BOLT-LMM."],
        notes="In UK Biobank, 13,819 deaths and 323,656 surviving participants contributed to the "
              "mortality GWAS. In iPSYCH, the ADHD analysis included 21,255 cases and 36,584 controls. "
              "The two additional ADHD variants approached significance in both alternative analyses. "
              "The authors found similar association statistics at previously implicated ADHD variants "
              "across the three approaches. These are counts at the genome-wide threshold in the original "
              "study. The discovery counts have no reported sampling intervals. Sample sizes come from "
              "Tables 1 and 2, counts from the mortality and iPSYCH results sections. "
              "https://pmc.ncbi.nlm.nih.gov/articles/PMC8948165/ 10.25",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.table(s, d.mx, top + 0.44, d.cw,
            [["Outcome", "Participants", "Case/control", "LT-FH", "LT-FH++"],
             ["UK Biobank mortality", "337,475", "0", "2", "10"],
             ["iPSYCH ADHD", "57,839", "5", "5", "7"]],
            col_w=[3.78, 2.12, 2.35, 1.62, d.cw - 9.87], size=20, row_h=0.94,
            align={1: "r", 2: "c", 3: "c", 4: "c"},
            colors={(1, 4): d.look["accent"], (2, 4): d.look["accent"]})
