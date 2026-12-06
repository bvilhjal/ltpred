"""Results slides: the report's own figures, one panel per slide, and the published GWAS."""

from report_sources import figure_and_numbers, numbers


def add_results(d):
    n = numbers()

    s = d.content(
        "The fast solver agrees with the exact one",
        sub=f"Report Figure 5a: {n['Nenginefam']} simulated nuclear families with age-dependent bounds",
        beat="result", evidence="simulation",
        link="So does the approximation in the default solver cost anything? For nuclear families we can check, "
             "because quadrature gives the exact answer.",
        source="Report Figure 5a · report/evidence/overview_demo.json · run " + n["Ndemorun"],
        key_points=["Each point is one family: solver minus quadrature.",
                    "Pearson–Aitken is as close to the reference as Gibbs at its default settings."],
        notes="The horizontal axis is the quadrature score and the vertical axis is what each solver adds to it, in "
              "thousandths of a liability SD. Grey is Gibbs and blue is Pearson–Aitken. For most families PA lies on "
              "the line. Its deviations are in the upper tail, where a family has several affected or bounded members "
              "and the two-moment approximation is applied more than once. Across a separate grid of 27 designs, the "
              f"correlation between PA and Gibbs never fell below {n['Naccmin']}.\n\nElapsed time 11:10.",
    )
    figure_and_numbers(d, s, "agreement", "a", [
        (n["Nengineparmse"], "RMSE of Pearson–Aitken against quadrature"),
        (n["Nenginegbrmse"], "RMSE of Gibbs at default settings"),
    ], f"The largest PA deviation was {n['Nenginepasamplemax']}, in rare families where several bounds interact.",
       alt="Residuals of Pearson–Aitken and Gibbs scores against nuclear-family quadrature.")

    s = d.content(
        "PA is as close to Gibbs as Gibbs is to itself",
        sub="A second Gibbs seed on the same cohort: gaps are 1 − correlation × 100,000",
        beat="result", evidence="simulation",
        link="That agreement looks perfect, but Gibbs is a sampler: two runs of the same families with different "
             "seeds do not agree perfectly either, so we measured that gap.",
        band="“PA equals Gibbs” is not distinguished from the sampler’s own noise.",
        source="benchmarks/bench_accuracy_gibbsspread_20261206.csv · benchmarks/RESULTS.md Table 1.2 · LTpred v0.8.4",
        key_points=["The middle column is two Gibbs runs of the same families, different seeds.",
                    "Pearson–Aitken is closer to a Gibbs run than that, in every structure."],
        notes="Gibbs is a Monte Carlo sampler, so two runs of the same families with different seeds differ. The "
              "middle column is that seed-to-seed gap and the left column is the gap between Pearson–Aitken and one "
              "of those runs, both as one minus the correlation. In all three family structures PA sits closer to a "
              "Gibbs run than another Gibbs run does, by a ratio of about 0.58. So we cannot distinguish “PA equals "
              "Gibbs” from the sampler’s own noise; what the evidence supports is that PA is at least as close to "
              "Gibbs as Gibbs is to itself. Against the truth nothing changes: the correlation with true genetic "
              "liability is 0.4092 for PA and 0.4093 for Gibbs in the parents cell. If PA were the exact posterior "
              "mean the ratio would be one half, and 0.58 is a little above that, which is what a small approximation "
              "error would do; this design does not test that, so we do not lean on it.\n\nElapsed time 12:00.",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.table(s, d.mx, top + 0.55, d.cw, [
        ["Family structure", "1 − corr(PA, Gibbs)", "1 − corr(Gibbs, Gibbs)", "Ratio"],
        ["Parents", "8.1", "14.3", "0.56"],
        ["Parents + siblings", "9.0", "15.4", "0.59"],
        ["Extended", "8.6", "14.8", "0.58"],
    ], col_w=[3.3, 3.5, 3.7, d.cw - 10.5], size=19, row_h=0.66, align={1: "r", 2: "r", 3: "r"})

    s = d.content(
        f"The same scores arrive {n['Nfoldpa']} times sooner",
        sub=f"Report Figure 4a: identical bounds, one thread, {n['Nlockfamilies']} nuclear families, {n['Nlockreps']} replicates",
        beat="result", evidence="timing",
        link="So the default solver is accurate. Because it is also deterministic, it can be compiled, and that is "
             "where the time goes.",
        source="Report Figure 4a · benchmarks/bench_ltfhplus_compare_1thread_20261206.csv · LTpred v0.8.4, "
               "LTFGRS 1.2.0, LTFHPlus 2.2.0 · Apple M2 Pro",
        key_points=["The axis is logarithmic: milliseconds per family.",
                    "Same algorithm on each row: PA against PA, Gibbs against both R Gibbs implementations."],
        notes="We gave LTpred and the R packages the same bounds and one thread each, with every arm warmed up on "
              f"the full family set. Pearson–Aitken in LTFGRS 1.2.0 takes {n['Nlockmsltfgrspa']} milliseconds per family and LTpred takes "
              f"{n['Nlockmsltpredpa']}, which is {n['Nfoldpa']} times faster. For Gibbs the gain is {n['Nfoldgibbs']} times over LTFHPlus and "
              f"{n['Nfoldgibbsltfgrs']} times over LTFGRS, which now implements Gibbs as well. LTpred’s Gibbs is closer to each of them "
              "than they are to each other. LTFHPlus is our own package, so this is mostly a comparison with "
              "ourselves.\n\nElapsed time 12:50.",
    )
    figure_and_numbers(d, s, "speed", "a", [
        (n["Nfoldpa"] + "×", "Pearson–Aitken against LTFGRS in R"),
        (n["Nfoldgibbs"] + "–" + n["Nfoldgibbsltfgrs"] + "×", "Gibbs against the two R Gibbs implementations"),
    ], f"Scores agree with the R packages to RMSE {n['Nlockpa']} (PA) and {n['Nlockgibbs']} (Gibbs).",
       alt="Time per family for Pearson–Aitken and Gibbs in LTpred and in the R packages.")

    s = d.content(
        "A rerun found a fault in how we timed",
        sub="The same 200 families on one thread: the archived run, then today’s tree twice",
        beat="result", evidence="timing",
        link=f"That {n['Nfoldpa']}× is new. It comes from rerunning the comparison against the current R release, and the "
             "rerun also showed that the script behind the old number no longer reproduces it.",
        band="Under the old contract, today’s code gives 117×.",
        source="benchmarks/bench_ltfhplus_compare_1thread_20261206{,_oldcontract}.csv · LTpred v0.8.4, "
               "LTFGRS 1.2.0 · Apple M2 Pro",
        key_points=["The warm-up has to reach the kernel the timed call uses.",
                    "The archived 1,425× stands: its tree had no 128-family switch."],
        notes="LTpred’s Pearson–Aitken switches from a serial to a parallel kernel at 128 families. The old benchmark "
              "warmed up on eight families, so it compiled the serial kernel, and the first call on 200 families paid "
              f"for loading the parallel one: about {n['Nlockwarmltpredpa']} milliseconds, against 0.95 for the call that follows. On the tree "
              "that produced the archived number there was no such switch, so its eight-family warm-up was enough "
              "and 1,425× stands. On today’s tree the same script gives 117×, a sixteen-fold artefact of the contract "
              f"that would have been quoted as a result. With the corrected contract the fold is {n['Nfoldpa']}×, 30% above the "
              "archived one because both sides moved: LTpred’s warm PA is 35% faster per family than at v0.4.1, and "
              "LTFGRS 1.2.0 is 3% faster than 1.0.1. The same release also added a Gibbs implementation, which is the "
              "fifth row on the previous slide. Another benchmark was using one core of this machine for the last "
              "three minutes of the rerun, so read the timings as descriptive.\n\nElapsed time 14:00.",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.table(s, d.mx, top + 0.55, d.cw, [
        ["Tree", "R release", "Warm-up", "LTpred PA, timed call", "LTFGRS PA / LTpred PA"],
        ["v0.4.1", "LTFGRS 1.0.1", "8 families", "1.28 ± 0.02 ms", "1,425 ± 22×"],
        ["v0.8.4", "LTFGRS 1.2.0", "8 families", "15.3 ± 0.7 ms", "117 ± 4×"],
        ["v0.8.4", "LTFGRS 1.2.0", "200 families", "0.95 ± 0.01 ms", f"{n['Nfoldpa']} ± 25×"],
    ], col_w=[1.1, 2.1, 1.75, 3.0, d.cw - 7.95], size=19, row_h=0.66, align={2: "c", 3: "r", 4: "r"})

    s = d.content(
        f"{n['Npopn']} register probands take 28 seconds",
        sub="Report Figure 4c: pedigree extraction, bounds and scoring, end to end",
        beat="result", evidence="timing",
        link="But a register analysis also has to find the relatives and build their bounds, so we timed the "
             "whole path from register rows to scores.",
        source="Report Figure 4c · benchmarks/bench_population_scale.csv (v0.7.4) · overview_demo.json (v0.8.2) · "
               "Apple M2 Pro, four threads",
        key_points=["Time grows in proportion to the number of probands over this range.",
                    "The orange point is a deeper pedigree: fewer probands, more relatives each."],
        notes=f"The blue line is a two-generation register of up to {n['Npoppeople']} people, scoring every child from "
              f"parent links and ages: {n['Npopsecs']} seconds and {n['Npoprss']} MiB at the largest size, or about {n['Npoprate']} probands "
              "per second. Each size was timed once after warm-up, so there is no interval on these points. The orange "
              "diamond is the three-generation example from the report, where each proband has a median of "
              f"{n['Ndemorel']} relatives within three degrees.\n\nElapsed time 15:00.",
    )
    figure_and_numbers(d, s, "speed", "c", [
        (n["Npopsecs"] + " s", f"for {n['Npopn']} probands from {n['Npoppeople']} register rows"),
        (n["Npoprss"] + " MiB", "peak process memory"),
    ], f"A denser three-generation register, {n['Ndemorel']} relatives per proband, took {n['Ndemogwassecs']} s for {n['Ndemopeople']} probands.",
       alt="Wall time against number of probands scored in simulated registers.")

    s = d.content(
        "Relatives and ages each add association signal",
        sub="Report Figure 6a: ten paired simulations of 4,000 case-enriched probands",
        beat="result", evidence="simulation",
        link="So the scores are cheap. But are they worth having? The first use is as a GWAS phenotype.",
        source="Report Figure 6a · benchmarks/bench_ltfhpp_personalization.csv · LTpred v0.6.2",
        key_points=["The dashed line is case–control status.",
                    "ADuLT adds ages, LT-FH adds relatives, LT-FH++ adds both."],
        notes="Each row is the mean chi-square at the causal markers, minus one, relative to case–control status in "
              f"the same simulated cohort. Ages alone give {n['Nncpadult']}, relatives alone {n['Nncpsinglek']}, and both together "
              f"{n['Nncpfull']}. Adding relatives to exactly the same proband bounds gave a paired gain of {n['Nncpadded']}. "
              "Sex and birth year are covariates in every analysis. In this design the relatives contribute more than "
              "the ages do.\n\nElapsed time 16:20.",
    )
    figure_and_numbers(d, s, "power", "a", [
        (n["Nncpfull"] + "×", "LT-FH++ against case–control status"),
        ("+" + n["Nncpadded"], f"from adding relatives (95% CI {n['Nncpaddedlow']}–{n['Nncpaddedhigh']})"),
    ], "Independent markers and separate families; a real GWAS adds LD and relatedness.",
       alt="Causal-marker signal relative to case–control status for ADuLT, LT-FH and LT-FH++.")

    s = d.content(
        "Published gains depended on the outcome",
        sub="Independent genome-wide significant associations (P < 5e−8) in each analysis",
        beat="result", evidence="published",
        link="But a simulation only returns what we built into it, so here are the same models on real data, "
             "from the R implementation.",
        band="The paper’s own reading: a large gain for mortality, little for ADHD.",
        source="Pedersen et al., Am J Hum Genet 2022 · doi.org/10.1016/j.ajhg.2022.01.009",
        key_points=["Compare the three bars within each outcome.",
                    "These analyses used the R implementation of the same models, with BOLT-LMM."],
        notes="In UK Biobank, the mortality analysis had 13,819 cases and 323,656 controls: no association with "
              "case–control status, two with LT-FH and ten with LT-FH++. In iPSYCH, ADHD had 21,255 cases and 36,584 "
              "controls: five, five and seven, and the two extra associations were close to significance in the other "
              "two analyses. For autism the counts were three, four and three, and for depression and schizophrenia no "
              "method found anything. Emil M. Pedersen was first author of that work. The paper itself concludes that "
              "there was little power improvement for ADHD, so the honest summary is that the gain is large for some "
              "outcomes and absent for others.\n\nElapsed time 17:40.",
    )
    top, bottom = d.body_box(sub=True, band=True)
    d.bar_chart(s, d.mx + 0.4, top + 0.1, d.cw - 0.8, bottom - top - 0.2,
                ["UK Biobank mortality (n = 337,475)", "iPSYCH ADHD (n = 57,839)"],
                [("Case–control", [0, 5]), ("LT-FH", [2, 5]), ("LT-FH++", [10, 7])],
                colors=["536675", "9CB1BF", d.look["accent"]], size=18, fmt="0")

    s = d.content(
        "At 40, the score ranks who is diagnosed by 70",
        sub=f"Report Figure 3c: {n['Ndemopredn']} simulated probands; own status withheld, relatives censored at 40",
        beat="result", evidence="simulation",
        link="So the score helps find associations. Because it needs no genotypes, it can also rank people who "
             "have none.",
        source="Report Figure 3c · report/evidence/overview_demo.json · run " + n["Ndemorun"],
        key_points=["Each point is a tenth of the cohort, ranked by the score at age 40.",
                    "The dashed line is the overall incidence."],
        notes="This is the prediction use. At each person’s fortieth birthday we withhold their own status, censor "
              "every relative at that date and score from the family alone, with an incidence curve estimated from "
              f"earlier records. Thirty years later, {n['Ndemotop']}% of the top tenth had been diagnosed against "
              f"{n['Ndemobottom']}% of the bottom tenth; overall it was {n['Ndemooverall']}%. The intervals treat people as "
              "independent, which they are not in a register with overlapping families, so read them as descriptive.\n\nElapsed time 18:50.",
    )
    figure_and_numbers(d, s, "demo", "c", [
        (n["Ndemotop"] + "%", "diagnosed by 70 in the top score decile"),
        (n["Ndemobottom"] + "%", f"in the bottom decile (overall {n['Ndemooverall']}%)"),
    ], f"Rank AUC {n['Ndemoauc']}. An absolute risk needs a further calibration against outcomes.",
       alt="Incidence between ages 40 and 70 by decile of the age-40 family score.")

    s = d.content(
        "Family history adds to a polygenic score",
        sub="Report Figure 6c: five paired train and test simulations; the combination is a ceiling",
        beat="result", evidence="simulation",
        link="But most cohorts with family records also have genotypes, so the practical question is whether "
             "the two scores overlap.",
        source="Report Figure 6c · benchmarks/bench_pgs_comparison.csv · LTpred v0.4.1",
        key_points=["The outcome is held-out R² with the true genetic liability.",
                    "The combination is a two-fold cross-fitted linear model, fitted on the truth."],
        notes=f"A polygenic score trained in half of each cohort reached an R² of {n['Nrspgs']} with true genetic liability "
              f"in the other half, and LT-FH reached {n['Nrsltfh']}. Combined they reached {n['Nrsjoint']}, a paired gain of "
              f"{n['Nrsadded']} over the polygenic score alone. Intuitively, the polygenic score sees the common variants it was "
              "trained on, while the family score sees everything the relatives share, measured with a great deal of "
              "noise. One caveat belongs with the combined number: its two weights were fitted against the held-out "
              "cohort’s true liability, which no real analysis can observe, so it is an upper bound rather than a "
              "deployable model. A deployable version fits the weights on the discovery half and applies them to the "
              "held-out half; we have not run it. In real data the combination should be fitted against observed "
              "outcomes.\n\nElapsed time 19:50.",
    )
    figure_and_numbers(d, s, "power", "c", [
        (n["Nrsjoint"], f"R² of the combination (PGS alone {n['Nrspgs']})"),
        ("+" + n["Nrsadded"], f"paired gain (95% CI {n['Nrsaddedlow']}–{n['Nrsaddedhigh']})"),
    ], f"The two scores correlate {n['Npgsfhcorr']}, so each carries much that the other lacks.",
       alt="Held-out R² for case–control status, LT-FH, a polygenic score and their combination.")
