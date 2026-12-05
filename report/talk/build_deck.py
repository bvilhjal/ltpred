#!/usr/bin/env python3
"""Build the LTpred methods seminar, revision 1, for package version 0.8.3.

From the LTpred checkout, run `python report/talk/build_deck.py --pdf --previews`.
The deck uses the local scientific-presentation kit, figures from retained
benchmark CSVs and model calculations checked by worked_example.py.
"""

import argparse
import csv
from pathlib import Path

from backup import add_backup
from deckkit import Deck
from family_example import add_example, add_opening, add_thresholds
from results import add_results

HERE = Path(__file__).resolve().parent
STEM = "LTpred_methods_talk"
AUTHOR = "Bjarni Jóhann Vilhjálmsson"


def add_estimand(d):
    s = d.content(
        "What can these records tell us about each person?",
        beat="question", evidence="theory", sub="Total liability is the sum of an additive genetic and a residual component.",
        link="But before we give either woman a number, we need to say what the number estimates.",
        band="Average the possible genetic liabilities given this family’s records.",
        source="LTpred model reference, docs/algorithm.md, equations 1–3.",
        key_points=["We standardise total liability to variance one.",
                    "A score of one is one unit of liability. It is not a probability."],
        notes="Under the basic model, total liability is a normally distributed sum of additive genetic and independent residual contributions. "
              "Only the diagnosis or age record is observed. A high liability may reflect either component. Relatives help us infer the part that is inherited, "
              "given the assumed covariance and the disease incidence in the target population. The expectation averages over the liabilities that could have generated the observations. "
              "Our inputs contain no marker genotypes. 1.55",
    )
    d.equation(s, d.mx, 1.97, d.cw, 0.88, r"\mu_i = \mathbb{E}[a_i \mid D_F,A,h^2,K] \qquad (1)", size=30)
    d.symbols(s, d.mx + 0.9, 3.30, d.cw - 1.65, [
        (r"\mu_i,\ a_i", "estimated mean and underlying additive genetic liability of person i"),
        (r"D_F", "recorded diagnoses, onset ages and follow-up in the family"),
        (r"A,\ h^2", "additive relationships and disease-specific liability-scale heritability"),
        (r"K", "population prevalence or cumulative incidence by age, sex and cohort"),
    ], sym_w=1.1, size=19, gap=0.15)


def add_encodings(d):
    s = d.content(
        "Which records go into each method?", beat="method",
        sub="Table 1. Four ways to describe the observations under the liability model.",
        link="So the choice between methods starts with which records we have and how we interpret them.",
        band="LT-FH++ and ADuLT use the same age-specific rule for the proband.",
        source="Hujoel et al. (2020) · Pedersen et al. (2022, 2023) · Dybdahl Krebs et al. (2024).",
        key_points=["Read down the middle column for whose history is used.",
                    "Base PA-FGRS treats censored controls as a mixture."],
        notes="LT-FH uses binary status and a population prevalence. LT-FH++ adds age, sex and birth cohort to the family records. ADuLT uses the same personalised construction for the proband alone. "
              "In base PA-FGRS the case exceeds the lifetime threshold. An unaffected relative may still develop disease, and age-specific incidence sets the censoring mixture weight. "
              "Use the published encoding when comparing methods. PA-FGRS and the Pearson–Aitken solver are different choices. "
              "Hujoel et al. (2020) https://doi.org/10.1038/s41588-020-0613-6. Pedersen et al. (2022, 2023) https://doi.org/10.1016/j.ajhg.2022.01.009 "
              "and https://doi.org/10.1038/s41467-023-41210-z. Dybdahl Krebs et al. (2024) https://pubmed.ncbi.nlm.nih.gov/39471805/ 4.55",
    )
    d.table(s, d.mx, 2.10, d.cw, [
        ["Method", "Whose records?", "How does a record enter?"],
        ["LT-FH", "Proband and relatives", "Binary status at one population threshold"],
        ["ADuLT", "Proband only", "Onset or follow-up at an age-specific threshold"],
        ["LT-FH++", "Proband and relatives", "Personal thresholds throughout the family"],
        ["Base PA-FGRS", "Family records", "Lifetime case threshold, mixture for censored controls"],
    ], col_w=[2.19, 3.13, d.cw - 5.32], size=18, row_h=0.69, colors={(3, 0): d.look["accent"]})


def add_engines(d):
    s = d.content(
        "Three ways to average over a family’s records", beat="method", evidence="theory",
        sub="Relatives contribute according to their genetic covariance with the proband.",
        link="Because most records give only a bound, the remaining task is to average over possible liabilities.",
        source="LTpred model reference, docs/algorithm.md, equation 7 and inference engines 1–2. See docs/estimation.md for quadrature.",
        key_points=["A parent and child have additive relationship one half.",
                    "PA is the single-trait default. Multi-trait scoring uses Gibbs with additive genetic and residual covariance."],
        notes="In the Gaussian model the genetic projection is linear if we know all full liabilities. To use diagnosis records, substitute the mean full liabilities compatible with the observations. "
              "For non-inbred relatives under the additive model, the off-diagonal covariance is the additive relationship times heritability. With h² of 0.5, the parent–offspring covariance is 0.25. "
              "In ordinary PA we condition exact onset pins jointly. Multiple interval observations are then folded in sequentially with a two-moment approximation, so processing order can matter. "
              "Gibbs samples from the constrained joint distribution and returns a Monte Carlo error. Zero Monte Carlo error for PA leaves approximation and posterior uncertainty. "
              "Quadrature integrates over parental factors in the supported single-trait, additive, non-inbred nuclear family. The displayed projection assumes nonsingular V and fixed model parameters. 6.05",
    )
    d.equation(s, d.mx, 1.98, d.cw, 0.76,
               r"\mu_i = c_i V^{-1}\,\mathbb{E}[\ell_F\mid D_F] \qquad (3)", size=29)
    d.symbols(s, d.mx + 0.7, 3.15, d.cw - 1.40, [
        (r"c_i,\ V", "genetic covariance with each family member, and their full-liability covariance matrix"),
        (r"\ell_F,\ D_F", "family liabilities and the observations that constrain them"),
    ], size=17.5, sym_w=1.18, gap=0.09)
    width = 3.73
    cards = [("Pearson–Aitken", "Update means and variances\none bound at a time.", "teal"),
             ("Gibbs sampling", "Draw liabilities inside the\nbounds and average them.", "gray"),
             ("Quadrature", "Integrate over the parents\nin additive nuclear families.", "gray")]
    for i, (title, body, tone) in enumerate(cards):
        d.box(s, d.mx + i * (d.cw - width) / 2, 4.56, width, 1.54,
              f"**{title}**\n{body}", tone=tone, size=21, small_rest=True)


def add_api(d):
    s = d.content(
        "One Python call returns a score per proband", beat="method",
        sub="Figure 4. A single-trait analysis in Python.",
        link="So the Python call can stay short once the family observations and heritability have been specified.",
        band="Join scores to genotypes by personal ID before the downstream GWAS.",
        source="LTpred v0.8.3 · docs/quickstart.md · report/talk/worked_example.py",
        key_points=["One record per observed person, with a personal ID and family role.",
                    "For a pedigree or population register, supply parent links and the target people."],
        notes="Use thresholds_from_cip with an empirical population cumulative-incidence curve. Assemble each family with families_from_columns. "
              "Here h² is the illustrative value used for Anna and Liv. The scalar h2 selects PA by default. "
              "Each entry of result.genetic is the posterior mean for the corresponding entry of result.pids. result.var['genetic'] is posterior variance. "
              "Gibbs also reports numerical Monte Carlo error in result.se. For the association test, include the appropriate ancestry, design and demographic covariates, and handle related target individuals. "
              "Install from a checkout with pip install -e '.[fast]' for optional Numba acceleration. The companion script runs this example end to end. 6.55",
    )
    left, middle = d.mx, d.mx + 6.44
    d.box(s, left, 2.35, 5.49, 1.12, "**Person records**\nFamily ID, personal ID, role, status, age", tone="gray", size=21, small_rest=True)
    d.box(s, left, 3.79, 5.49, 1.12, "**Model inputs**\nPopulation incidence and heritability", tone="gray", size=21, small_rest=True)
    d.arrow(s, left + 5.54, 2.92, middle - 0.10, 3.38, color=d.look["gray"])
    d.arrow(s, left + 5.54, 4.35, middle - 0.10, 3.80, color=d.look["gray"])
    d.box(s, middle, 2.67, d.cw - 6.44, 1.91,
          "**Score the prepared families**\n`result = estimate_liability(`\n`    families, h2=0.5)`\n`result.pids, result.genetic`",
          tone="teal", size=19, align="l")


def add_limits(d):
    with (HERE.parents[1] / "benchmarks/bench_calibration.csv").open(newline="") as handle:
        data = [row for row in csv.DictReader(handle) if row['panel'] == 'misspec']
    x = [float(row['assumed_h2']) for row in data]
    y = [float(row['slope_pa']) for row in data]
    se = [float(row['se_slope_pa']) for row in data]
    corrs = [float(row['corr_pa']) for row in data]
    s = d.content(
        "The score’s scale depends on heritability", beat="limits", evidence="simulation",
        sub="Figure 7. Five simulated cohorts of 3,000 families. True h² = 0.50.",
        link="But stronger association tells us little about the absolute scale of the liability estimate.",
        band=f"Correlation with true genetic liability stays between {min(corrs):.3f} and {max(corrs):.3f}.",
        source="LTpred · bench_calibration.csv · benchmark 12, Table 12.2. Points show means across cohorts ± 1 SE.",
        key_points=["A slope of one means the scale is correct.",
                    "A similar correlation can coexist with very different calibration."],
        notes="These families have parents and siblings and a population prevalence of 5%. The regression is of the true additive genetic liability on the estimated score. "
              "A slope above one means the spread of the scores is too small. Supplying h² of 0.2 yields slope 2.24, while 0.8 yields 0.68. "
              "Specified incidence, censoring, family relationships and shared environmental covariance matter as well. If the disease architecture changes with age or familial reporting is selective, "
              "using a more precise solver does not repair the observation model. One can at least estimate the wrong answer quite precisely. 11.35",
    )
    top, bottom = d.body_box(sub=True, band=True)
    h = bottom - top - 0.10
    fig, ax = d.new_figure(d.cw, h, layout=None)
    fig.subplots_adjust(left=0.13, right=0.96, top=0.94, bottom=0.23)
    ax.axhline(1, color="#536675", linewidth=1.4, linestyle="--")
    ax.errorbar(x, y, yerr=se, fmt='o-', color='#0072B2', capsize=4, zorder=3)
    for index, dx, dy in [(0, 10, -2), (3, 9, 13), (-1, -7, -15)]:
        ax.annotate(f"{y[index]:.2f}", (x[index], y[index]), xytext=(dx, dy), textcoords='offset points', weight='bold', fontsize=15)
    ax.text(0.82, 1.065, "Correct scale", ha='right', color='#536675', fontsize=13)
    ax.set(xlim=(0.16, 0.84), ylim=(0.36, 2.48), xticks=x, yticks=[0.5, 1.0, 1.5, 2.0],
           xlabel="Heritability supplied to LTpred", ylabel="Calibration slope")
    path = d.save_figure(fig, 'heritability_calibration.png')
    d.figure(s, path, d.mx, top, d.cw, h, alt="At true heritability 0.5 the calibration slope is 1.01. It falls from 2.24 to 0.68 as supplied heritability rises from 0.2 to 0.8.")


def add_takehome(d):
    s = d.content(
        "Whose diagnosis belongs in the score?", beat="takehome",
        sub="The intended use determines what we condition on.",
        link="So before scoring Anna or Liv, choose the analysis and the date at which the records are available.",
        band="For prediction, freeze each relative’s record on the proband’s prediction date.",
        source="LTpred v0.8.3 · docs/quickstart.md · docs/tutorial.md · github.com/bvilhjal/ltpred",
        key_points=["A GWAS phenotype can use the proband’s own observed diagnosis.",
                    "A family-history predictor withholds it. A prospective risk probability needs a separate model and validation."],
        notes="Return to Anna and Liv. For GWAS we used their own diagnoses and their mothers’ ages at onset. For family-history prediction, keep each proband ID but leave her own record uninformative. "
              "Censor every relative at their own attained age on that calendar date. A mother’s future diagnosis cannot enter an earlier prediction. "
              "For related GWAS targets, shared family records can affect null calibration, so assess the chosen association test in the actual design. The package and method citations are in CITATION.cff. "
              "Credit the LT-FH, LT-FH++, ADuLT and PA-FGRS groups for their respective methods and SMARTbiomed for supporting the LTpred software. 12.25",
    )
    d.box(s, d.mx + 0.20, 2.69, 3.17, 1.34,
          "**Anna and Liv**\nSame own onset at 50", tone="gray", size=20, small_rest=True)
    for center, title, detail, tone in [(2.69, "GWAS phenotype", "Include own diagnosis and relatives’ records.", "teal"),
                                        (4.38, "Family-history prediction", "Withhold own status. Use relatives observed by then.", "gray")]:
        x = d.mx + 4.88
        d.arrow(s, d.mx + 3.48, 3.36, x - 0.12, center, color=d.look['gray'])
        d.box(s, x, center - 0.57, d.cw - 5.00, 1.14, f"**{title}**\n{detail}", tone=tone, size=20, small_rest=True)


def build(outdir):
    d = Deck(STEM, outdir, look="talk", label="Methods seminar · LTpred v0.8.3 · December 2026",
             title="LTpred: genetic liability from family records", presenters=AUTHOR,
             affiliation="National Centre for Register-based Research, Aarhus University")
    d.cover("LTpred\nGenetic liability from family records",
            subtitle="LTpred extends LT-FH++ and ADuLT, two methods we developed for GWAS.",
            notes="We developed LT-FH++ and ADuLT to bring age at diagnosis into association studies, with and without family history. LTpred extends those methods and puts them in one Python package. "
                  "Emil M. Pedersen was first author on both papers, which I coauthored with colleagues. Start with two families to see what the ages actually change. "
                  "Methods seminar for statistical geneticists and register researchers. Talk revision 1, based on LTpred v0.8.3. 0.25")
    d.section("Family history")
    add_opening(d)
    add_estimand(d)
    add_example(d)
    d.section("The liability model")
    add_thresholds(d)
    add_encodings(d)
    add_engines(d)
    add_api(d)
    d.section("Evidence")
    add_results(d)
    add_limits(d)
    d.section("Using LTpred")
    add_takehome(d)
    add_backup(d)
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="export PDF with LibreOffice")
    parser.add_argument("--previews", action="store_true", help="also export PDF and render each slide")
    args = parser.parse_args()
    deck = build(HERE)
    files = deck.save(pdf=args.pdf or args.previews)
    print(f"{files['slides']} slides · {files['pptx']} · changed={files['pptx_changed']}")
    if args.previews:
        print(f"{len(deck.render_pages(files['pdf']))} page previews")
