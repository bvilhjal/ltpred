#!/usr/bin/env python3
"""Build the LTpred methods seminar, revision 4, for package version 0.8.4.

    ~/anaconda3/bin/python report/talk/build_deck.py --pdf --previews

The talk follows the overview report: its figures are placed as they are, one
panel per slide, its numbers are read from report/tables/overview_numbers.tex,
and the two-family example is computed by worked_example.py.  Regenerate the
report figures (report/overview_figures.py) before rebuilding the deck.
"""

import argparse
from pathlib import Path

from backup import add_backup
from deckkit import Deck, MARKS
from family_example import add_encodings, add_example, add_opening, add_takehome, add_thresholds
from report_sources import numbers, place
from results import add_results

HERE = Path(__file__).resolve().parent
STEM = "LTpred_methods_talk"        # one name per deck; git holds the revisions
AUTHOR = "Bjarni Jóhann Vilhjálmsson"
OTHERS = MARKS[4]                   # slate: the published methods
OURS = MARKS[0]                     # blue: LTpred
PAPERS = "Hujoel et al. 2020 · Pedersen et al. 2022, 2023 · Dybdahl Krebs et al. 2024"
COLUMNS = ["Relatives", "Onset ages", "Uncertain onset timing", "Time per family"]


def published(n):
    """The published rows of the gap matrix; the last column is our own matched R timing."""
    return [
        ("LT-FH", ["yes", ("no", "one threshold"), None, None], OTHERS),
        ("ADuLT", [("no", "proband only"), "yes", ("part", "pins each onset"), None], OTHERS),
        ("LT-FH++", ["yes", "yes", ("part", "pins each onset"),
                     ("part", f"{n['Nlockmsltfhplus']} ms in R")], OTHERS),
        ("PA-FGRS", ["yes", ("part", "for controls only"), "yes",
                     ("part", f"{n['Nlockmsltfgrspa']} ms in R")], OTHERS),
    ]


def add_history(d):
    s = d.content(
        "Each step used more of the family record",
        sub="Liability-threshold phenotypes for GWAS, in the order they were published",
        beat="background",
        link="But a mother’s age is only the latest detail to be used; the field reached it in steps.",
        source=PAPERS,
        key_points=["Each method keeps the liability-threshold model and changes what a record contributes.",
                    "LT-FH++ and ADuLT are ours; LTpred started as their Python port."],
        notes="LT-FH replaced case–control status by a posterior mean liability given binary family history. LT-FH++ "
              "added the ages, with incidence curves by sex and birth cohort, and ADuLT did the same for the proband "
              "alone. PA-FGRS replaced the sampler by the deterministic Pearson–Aitken calculation and treated "
              "controls who are still at risk as a mixture. The first commit of LTpred, on 7 July, reads ‘Implement "
              "LT-FH++ in Python’. The five months since went into checking that it had.\n\n"
              "[STORY: how did LTpred start, and what did you expect to find? The repository only records the date "
              "and the title of the first commit.]\n\nElapsed time 2:00.",
    )
    top, bottom = d.body_box(sub=True)
    d.timeline(s, d.mx, top, d.cw, [
        ("2020", "LT-FH: family history as a liability"),
        ("2022", "LT-FH++: ages, sex and birth cohort"),
        ("2023", "ADuLT: ages for the proband alone"),
        ("2024", "PA-FGRS: fast, censored controls"),
        ("2026", "{b|This talk:} all four in one package"),
    ], highlight=4, h=bottom - top, size=19)


def add_gap(d, filled):
    n = numbers()
    if filled:
        ours = ["yes", "yes", ("yes", "choose the encoding"), ("yes", f"{n['Nlockmsltpredpa']} ms")]
        s = d.content(
            "One package now covers every column", beat="meaning",
            sub="The matrix from the start of the talk, with our row filled in",
            link="So what has changed since the matrix we started from? Only the last row.",
            band="The models are published; LTpred makes them one fast estimator.",
            source=PAPERS + " · timings: report Figure 4a",
            key_points=["Nothing in the last row is a new statistical model.",
                        "The third column is a choice the analyst still has to make."],
            notes="Every cell in the last row is something one of the published methods already does. What LTpred "
                  "adds is that they are the same call with a different argument, and that the deterministic solver "
                  f"is {n['Nfoldpa']} times faster than its R counterpart. The package also fits heritability from "
                  "independent families and extracts pedigrees from register rows, which are in the report and the "
                  "backup slides. It is, to a first approximation, a port. It is a fairly quick port.\n\nElapsed time 21:30.",
        )
    else:
        ours = [(None, "to be shown")] * 4
        s = d.content(
            "Each method uses part of the record", beat="background",
            sub="What each published method handles, from its own paper and our timings",
            link="But each of those steps solved one problem and left another.",
            source=PAPERS + " · timings: our matched R runs, report Figure 4a",
            key_points=["Read across a row: what the method does well, then where it stops.",
                        "No row is green all the way across, and the rows are four different programs."],
            notes="LT-FH uses the relatives and ignores the ages. ADuLT uses the ages and ignores the relatives. LT-FH++ "
                  "uses both and pins every case at her onset age, which is right when onset follows the threshold and "
                  "too confident when recorded ages are noisy. PA-FGRS makes the opposite choice for cases and handles "
                  "controls still at risk. The last column is time per family on one thread for the two R packages we "
                  "timed, LTFHPlus and LTFGRS; we did not time the other two. Our row is still empty.\n\nElapsed time 3:10.",
        )
    top, _ = d.body_box(sub=True, band=filled)
    d.gap_matrix(s, d.mx, top + 0.05, d.cw, COLUMNS, published(n) + [("LTpred", ours, OURS)], highlight=4,
                 row_h=0.6, head_h=0.62, label_w=2.0, size=17)


def add_question(d):
    s = d.content(
        "Can one estimator serve every encoding?",
        sub="We expected the methods to differ in the bounds and in nothing else",
        beat="question", evidence="theory",
        link="So why are there four programs? Because each paper shipped its own, while the quantity they estimate "
             "is the same.",
        band="The estimand: mean genetic liability given the records and the model.",
        source="report/ltpred_methods.pdf, Section 1 · docs/algorithm.md",
        key_points=["Read every symbol once.",
                    "The estimand is a liability; a risk in percent is a different quantity."],
        notes="Total liability is the sum of an additive genetic part and everything else, with variance one. A "
              "diagnosis tells us about the total. The relatives’ records tell us about the genetic part, because "
              "that is the part relatives share. What we want is the average genetic liability of person i among all "
              "the ways the family’s liabilities could be arranged that agree with the records. If the four methods "
              "differ only in what a record allows, one estimator should serve all of them, and it should agree with "
              "an exact calculation where one exists.\n\nElapsed time 4:10.",
    )
    top, _ = d.body_box(sub=True, band=True)
    d.equation(s, d.mx, top + 0.1, d.cw, 0.95,
               r"\widehat{A}_i \;=\; \mathbb{E}\!\left[A_i \mid \mathcal{D}_i,\ \theta\right]", size=30)
    d.symbols(s, d.mx + 1.3, top + 1.4, d.cw - 2.6, [
        (r"A_i", "additive genetic liability of person i, in SD of total liability"),
        (r"\mathcal{D}_i", "diagnoses, onset ages and follow-up in the family of i"),
        (r"\theta", "incidence curves, relationships and heritability, all supplied"),
    ], size=19, sym_w=1.0, gap=0.15)


def add_overview(d):
    s = d.content(
        "Records become bounds, bounds become a score",
        sub="The method at a glance; the next slides open the second and third stages",
        beat="method",
        link="So we built the estimator in stages, and only one of them knows which method is being run.",
        addresses="The published encodings were introduced as separate methods; here only the Bounds stage differs between them",
        source="LTpred v0.8.4 · report/ltpred_overview.pdf, Figure 2 · docs/quickstart.md",
        key_points=["Name what goes into each stage and what comes out.",
                    "The encodings of LT-FH, LT-FH++, ADuLT and PA-FGRS all live in the orange stage."],
        notes="Register rows carry a diagnosis, an age and two parent identifiers. The second stage turns each row "
              "into a bound on that person’s total liability, using the incidence for their age, sex and birth cohort. "
              "The third stage says how much each relative’s liability tells us about the proband, from the pedigree "
              "and a supplied heritability. The last stage averages. For a register this is one call, "
              "estimate_liabilities, which also extracts the pedigrees.\n\nElapsed time 5:00.",
    )
    top, bottom = d.body_box(sub=True)
    d.overview(s, d.mx, top + 0.15, d.cw, bottom - top - 0.35, [
        ("Records", "Diagnoses, ages and parent links from the register", "slate", "database"),
        ("Bounds", "Incidence by age, sex and cohort bounds each liability", "orange", "ruler"),
        ("Family model", "Relationships and h² weigh each relative’s record", "violet", "users"),
        ("Score", "Mean genetic liability: one number per person", "blue", "sigma"),
    ])


def add_engines(d):
    s = d.content(
        "Three solvers average over what the bounds allow",
        sub="The projection is linear; the mean of the bounded liabilities is the hard part",
        beat="method", evidence="theory",
        link="So whichever encoding we choose, what remains is one average over the liabilities it allows.",
        source="report/ltpred_methods.pdf, Sections 1 and 4 · docs/algorithm.md",
        key_points=["A parent and child have relationship one half, so covariance h²/2.",
                    "Pearson–Aitken is the default; Gibbs handles several traits; quadrature is the reference."],
        notes="If we knew every liability in the family, the genetic liability of the proband would be a linear "
              "regression on them. We only know bounds, so we replace the liabilities by their mean inside the "
              "bounds. Pearson–Aitken folds in one bound at a time and keeps two moments; it is deterministic and "
              "exact for pinned onsets plus at most one interval. Gibbs samples inside the bounds. Its Monte Carlo "
              "standard errors measure sampling variation. It also holds intervals narrower than 10⁻⁸ fixed and "
              "approximates the inverse Gaussian CDF in the far tails, beyond about 38 SD. For an additive, "
              "noninbred nuclear family we can integrate over the two parents by quadrature to check the other "
              "solvers.\n\nElapsed time 10:00.",
    )
    top, bottom = d.body_box(sub=True)
    d.equation(s, d.mx, top + 0.03, d.cw, 0.82,
               r"\widehat{A}_i \;=\; \operatorname{Cov}(A_i, L_F)\,\operatorname{Var}(L_F)^{-1}\,"
               r"\mathbb{E}\!\left[L_F \mid \mathcal{D}_i,\ \theta\right]", size=27)
    d.symbols(s, d.mx + 0.7, top + 1.15, d.cw - 1.4, [
        (r"L_F", "total liabilities of the family members used for the score"),
        (r"\mathbb{E}[L_F \mid \mathcal{D}_i, \theta]", "their mean inside the bounds, which the solver computes"),
    ], size=17.5, sym_w=2.3, gap=0.09)
    width, y = 3.73, bottom - 1.85
    cards = [("Pearson–Aitken", "One bound at a time.\nThe default.", "jade", "calculator"),
             ("Gibbs sampling", "Draws inside the bounds.\nSeveral traits.", "violet", "dice-5"),
             ("Quadrature", "Integrates over the parents.\nNumerical reference.", "slate", "target")]
    for i, (title, body, tone, icon) in enumerate(cards):
        d.box(s, d.mx + i * (d.cw - width) / 2, y, width, 1.6, f"**{title}**\n{body}", tone=tone, size=20,
              small_rest=True, icon=icon)


def add_limits(d):
    n = numbers()
    s = d.content(
        "The score is only as good as what we supply",
        sub="Report Figure 7a: a wrong h² moves the scale of the score and leaves the ranking",
        beat="limits", evidence="simulation",
        link="But all of this rests on what we fed the model, and you should hear where that goes wrong from us.",
        source="Report Figures 6b, 7a and 7b · benchmarks/bench_calibration.csv, bench_confounding.csv, "
               "bench_pafgrs_mixture.csv",
        key_points=["A slope of one means the score is on the right scale.",
                    "Each limit on the right has a figure in the backup slides."],
        notes="These are the same simulated families, rescored with seven values of h²; the true value is 0.5. "
              "First, the heritability is an input. Supplying 0.2 when the truth is 0.5 gives scores that are too "
              f"narrow, with a calibration slope of {n['Ncalslopehi']}, and supplying 0.8 gives {n['Ncalslopelo']}. The ranking "
              f"hardly changes (correlation {n['Ncalcorrlo']} to {n['Ncalcorrhi']}), so for a GWAS this matters less than for prediction. Second, one incidence curve for "
              f"all birth cohorts turns a cohort trend into association signal: a null inflation of {n['Nlgcsingle']} in our "
              "simulation. Third, pinning onsets is too confident when onset timing is noisy. Finally, everything we "
              "have shown from LTpred itself is simulated; the real-data results are from the R packages. A faster "
              "solver repairs none of this. One can at least estimate the wrong answer quite precisely.\n\nElapsed time 20:50.",
    )
    top, bottom = d.body_box(sub=True)
    fx, _, fw, _ = place(d, s, "calibration", "a", d.mx, top, 7.0, bottom - top - 0.1,
                         "Calibration slope and correlation with truth against the heritability supplied to the model.",
                         align="l")
    x = fx + fw + 0.5
    d.bullets(s, x, top + 0.1, d.mx + d.cw - x, bottom - top - 0.2, [
        f"Supplied h²: slope {n['Ncalslopehi']} at 0.2, {n['Ncalslopelo']} at 0.8",
        f"One threshold for all cohorts: null λ {n['Nlgcsingle']}",
        f"Pinned onsets, noisy timing: slope {n['Nmixdeppin']}",
        "LTpred’s own evidence is simulated",
    ], size=19, gap=12)


def build(outdir):
    d = Deck(STEM, outdir, look="talk", label="Methods seminar · LTpred v0.8.4 · December 2026",
             title="LTpred: genetic liability from family records", presenters=AUTHOR,
             affiliation="National Centre for Register-based Research, Aarhus University")
    d.cover("LTpred\nGenetic liability from family records",
            subtitle="LT-FH, LT-FH++, ADuLT and PA-FGRS in one package, at register scale",
            notes="LTpred estimates a person’s genetic liability to a disease from the diagnoses and ages of their "
                  "family, without genotypes. The models are published; four of them, two of which we developed. The "
                  "package puts them behind one estimator and makes them fast enough for a register. Start with two "
                  "families.\n\nMethods seminar for statistical geneticists and register researchers. Talk revision 4 "
                  "describes LTpred v0.8.4.\n\nElapsed time 0:25.")
    d.section("Why")
    add_opening(d)
    add_history(d)
    add_gap(d, filled=False)
    add_question(d)
    d.section("How", color="blue")
    add_overview(d)
    add_thresholds(d)
    add_example(d)
    add_encodings(d)
    add_engines(d)
    d.section("What we found")
    add_results(d)
    d.section("So what")
    add_limits(d)
    add_gap(d, filled=True)
    add_takehome(d)
    d.closing("Thank you", lines=[
        "LT-FH++ and ADuLT: **Emil M. Pedersen** and colleagues",
        "PA-FGRS: M. Dybdahl Krebs and colleagues · LT-FH: M. L. A. Hujoel and colleagues",
        f"{AUTHOR} · NCRR, Aarhus University · SMARTbiomed",
        "github.com/bvilhjal/ltpred",
    ], notes="Name the people whose methods these are. Take questions with the limits slide on the screen.")
    add_backup(d)
    return d


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", action="store_true", help="export PDF with LibreOffice")
    parser.add_argument("--previews", action="store_true", help="also export PDF and render each slide")
    parser.add_argument("--draft", action="store_true", help="save despite open checks, for a look only")
    args = parser.parse_args()
    deck = build(HERE)
    files = deck.save(pdf=args.pdf or args.previews, strict=not args.draft)
    print(f"{files['slides']} slides · {files['pptx']} · changed={files['pptx_changed']}")
    if args.previews:
        print(f"{len(deck.render_pages(files['pdf']))} page previews")
