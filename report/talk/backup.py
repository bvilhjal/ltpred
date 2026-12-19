"""Backup slides: the detail a referee asks for, each with the picture or equation that answers it."""

from report_sources import FIGURES, SMALLEST_LABEL_PT, numbers, place


def add_backup(d):
    n = numbers()
    d.section("Backup")

    s = d.content(
        "Backup: the four encodings in detail",
        sub="How each published method reads a record under the liability model",
        source="Hujoel et al. 2020 · Pedersen et al. 2022, 2023 · Dybdahl Krebs et al. 2024",
        notes="LT-FH uses binary status and one population prevalence. LT-FH++ adds age, sex and birth cohort for "
              "everyone in the family, and ADuLT uses the same construction for the proband alone. In PA-FGRS a case "
              "exceeds the lifetime threshold and an unaffected relative is a mixture whose weight comes from the "
              "incidence at their current age. PA-FGRS, the encoding, and Pearson–Aitken, the solver, are separate "
              "choices in LTpred.",
    )
    top, _ = d.body_box(sub=True)
    d.table(s, d.mx, top + 0.15, d.cw, [
        ["Method", "Whose records?", "How does a record enter?"],
        ["LT-FH", "Proband and relatives", "Binary status at one lifetime threshold"],
        ["ADuLT", "Proband only", "Onset pinned, follow-up bounded, at the age-specific threshold"],
        ["LT-FH++", "Proband and relatives", "The same age-specific bounds for everyone in the family"],
        ["PA-FGRS", "Proband and relatives", "Lifetime threshold for cases, mixture for controls still at risk"],
    ], col_w=[1.9, 3.1, d.cw - 5.0], size=18, row_h=0.72)

    s = d.content(
        "Backup: the Pearson–Aitken update",
        sub="One bound at a time: truncate one liability, then pass the change to the others",
        evidence="theory",
        source="Pearson 1903 · Aitken 1935 · Mendell and Elston 1974 · report/ltpred_methods.pdf, Section 4",
        notes="Truncating coordinate i moves its mean and shrinks its variance. Every other coordinate moves in "
              "proportion to its regression slope on i, and the covariance changes by the product of the two slopes. "
              "The update is exact for one interval. With several, each truncated distribution is replaced by a "
              "Gaussian with the same two moments before the next bound is folded in, which is where the small "
              "deviations from quadrature come from.",
    )
    top, _ = d.body_box(sub=True)
    d.equation(s, d.mx, top + 0.15, d.cw, 1.25,
               r"m_j \leftarrow m_j + \frac{\Sigma_{ji}}{v_i}\,(m^\star - m_i), \qquad"
               r"\Sigma_{jk} \leftarrow \Sigma_{jk} + \frac{\Sigma_{ji}\Sigma_{ik}}{v_i^{2}}\,(v^\star - v_i)", size=24)
    d.symbols(s, d.mx + 0.9, top + 1.8, d.cw - 1.8, [
        (r"m_i,\ v_i", "mean and variance of liability i before its bound is applied"),
        (r"m^\star,\ v^\star", "the same two moments after truncation to the bound"),
        (r"\Sigma", "covariance of the liabilities still to be processed, and of the target"),
    ], size=18, sym_w=1.3)

    s = d.content(
        "Backup: six family histories under one model",
        sub="Report Figure 1: h² = 0.5, the proband’s own status withheld",
        evidence="schematic",
        source="Report Figure 1 · analytical construction in report/overview_figures.py",
        notes=f"The family in panel a gives the proband a score of {n['Nconceptpanela']}. Two parents diagnosed at 52 give "
              f"{n['Nconceptboth']}, and a family in which nobody has been diagnosed gives {n['Nconceptundiag']}: being "
              "disease-free is information too, though not much of it.",
    )
    top, bottom = d.body_box(sub=True)
    d.report_figure(s, FIGURES / "overview_concept.pdf", d.mx, top, d.cw, bottom - top - 0.1,
                    label_pt=SMALLEST_LABEL_PT, kind="overview",
                    alt="A pedigree, the threshold curve by age, and the proband score for six family histories.")

    panels = [
        ("Backup: the onset model decides the encoding", "calibration", "b",
         "Report Figure 7b: calibration slope under heavy mid-life censoring",
         "Report Figure 7b · benchmarks/bench_pafgrs_mixture.csv · LTpred v0.6.2",
         f"When onset follows threshold crossing, pinned onsets are calibrated ({n['Nmixcrosspin']}) and lifetime intervals "
         f"are not ({n['Nmixcrossbase']}). When onset timing is independent of liability among cases, the PA-FGRS mixture is "
         f"calibrated ({n['Nmixstochmix']}). In between, with onset only partly tracking liability, pinning gives {n['Nmixdeppin']} "
         f"and lifetime intervals give {n['Nmixdepbase']}. Both depart from one, in opposite directions.",
         "Calibration slopes of four case and control encodings under three onset models."),
        ("Backup: cohort trends inflate one threshold", "power", "b",
         "Report Figure 6b: genomic inflation on cohort-stratified null markers",
         "Report Figure 6b · benchmarks/bench_confounding.csv · LTpred v0.4.0",
         f"Prevalence rises up to fourfold over thirty birth years and null allele frequencies drift with cohort. One "
         f"threshold for everyone gives a null inflation of {n['Nlgcsingle']}; case–control status gives {n['Nlgccc']}; "
         f"cohort-specific thresholds give {n['Nlgccohort']}. No covariates were included, to isolate the mechanism.",
         "Genomic inflation factor against the size of the cohort trend for three phenotypes."),
        ("Backup: selected families bias the heritability fit", "fitting", "b",
         f"Report Figure 8b: fitted h² in five cohorts of {n['Nipwn']} families per design",
         "Report Figure 8b · benchmarks/bench_ascertainment.csv · LTpred v0.4.0",
         f"A population sample gives {n['Nipwpop']}. When families are selected on the phenotype, the unweighted fit runs "
         f"to its upper bound. With known inclusion probabilities, inverse-probability weights give {n['Nipwen']} and "
         f"{n['Nipwcc']}. If only affected probands are sampled the weights are undefined. "
         f"Even with population sampling, the moment fit can fail for a rare trait. In a separate check at 1% prevalence, "
         f"the mean over 25 seeds was {n['Nhemean']} for a true h² of 0.20. The pairwise estimate was {n['Nhepw']} "
         f"(sampling SE {n['Nhepwse']}). This is one fixed cohort, described in benchmark Table 5.2.",
         "Fitted heritability with and without inverse-probability weights for five sampling designs."),
    ]
    for title, name, letter, sub, source, notes, alt in panels:
        s = d.content(title, sub=sub, evidence="simulation", source=source, notes=notes)
        top, bottom = d.body_box(sub=True)
        place(d, s, name, letter, d.mx, top, d.cw, bottom - top - 0.1, alt)

    s = d.content(
        "Backup: the rerun, arm by arm",
        sub="200 nuclear families, one thread, twelve replicates, full-size warm-up",
        source="benchmarks/bench_ltfhplus_compare_1thread_20261206.csv · LTpred v0.8.4 · Apple M2 Pro",
        notes="Warm-up is the first full-size call and warm is the identical call that follows. The LTpred PA row is "
              "the one to read for the contract: about 129 milliseconds on the first call and 0.95 on the second. The "
              "agreement is in the ledger: LTpred’s Gibbs is 0.0040 from each R Gibbs implementation while the two R "
              "implementations are 0.0051 from each other, and the two PA implementations are 0.00008 apart. LTFGRS "
              "1.2.0’s PA arm peaks about 107 MiB above 1.0.1’s, so the archived memory row is a statement about a "
              "superseded release. Another benchmark occupied one core of this machine for the last three minutes of "
              "the run, so the timing columns are descriptive.",
    )
    top, _ = d.body_box(sub=True)
    d.table(s, d.mx, top + 0.15, d.cw, [
        ["Arm", "Warm-up s", "Warm s", "ms per family", "Peak RSS MiB"],
        ["LTFHPlus 2.2.0 Gibbs", "9.854 ± 0.105", "9.878 ± 0.072", "49.39 ± 0.36", "440.5 ± 0.9"],
        ["LTFGRS 1.2.0 Gibbs", "9.907 ± 0.070", "9.997 ± 0.074", "49.98 ± 0.37", "435.1 ± 0.8"],
        ["LTFGRS 1.2.0 PA", "1.791 ± 0.013", "1.763 ± 0.010", "8.81 ± 0.05", "367.1 ± 1.3"],
        ["LTpred Gibbs", "6.011 ± 0.025", "5.900 ± 0.034", "29.50 ± 0.17", "179.8 ± 0.1"],
        ["LTpred PA", "0.1287 ± 0.0046", "0.00095 ± 0.00001", "0.00476 ± 0.00006", "178.5 ± 0.1"],
    ], col_w=[2.75, 2.3, 2.35, 2.35, d.cw - 9.75], size=17, row_h=0.6, align={1: "r", 2: "r", 3: "r", 4: "r"})

    s = d.content(
        "Backup: can the suite fail?",
        sub="Four deliberate degradations that the suite’s own metrics must flag; three replicates each",
        source="benchmarks/bench_flip_checks.csv · benchmarks/RESULTS.md §37 · LTpred v0.8.4",
        notes="A benchmark suite that has never failed is not evidence, so this script degrades the inputs or the "
              "settings of four existing cells and requires the suite’s own metric to notice. All four degradations "
              "were flagged in every replicate, twelve of twelve. Two of the intact arms double as reproductions: the "
              "permuted-score check’s intact NCP ratio of 1.34 to 1.48 brackets the committed 1.47, and the "
              "wrong-heritability check’s degraded slope of 2.18 to 2.44 matches the 2.24 on the limits slide. The "
              "degradations are coarse, so this proves that the metrics are wired to the right quantities, not that "
              "the suite is finely calibrated.",
    )
    top, _ = d.body_box(sub=True)
    d.table(s, d.mx, top + 0.15, d.cw, [
        ["Check", "Degradation", "Metric", "Intact", "Degraded"],
        ["F1", "Gibbs draws ÷ 10", "1 − corr(PA, Gibbs)", "0.00007–0.00009", "0.00066–0.00076"],
        ["F2", "Liability score permuted", "Causal-SNP NCP ratio", "1.34–1.48", "−0.07 to +0.02"],
        ["F3", "h² assumed 0.2 (truth 0.5)", "Calibration slope", "0.94–1.07", "2.18–2.44"],
        ["F4", "Relatives’ bounds shuffled", "corr(estimate, true g)", "0.38–0.46", "0.21–0.28"],
    ], col_w=[1.15, 3.3, 2.95, 2.2, d.cw - 9.6], size=17, row_h=0.6, align={3: "r", 4: "r"})
