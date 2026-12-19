"""Anna and Liv: the opening families, their bounds, their scores and the closing slide."""

import numpy as np
from scipy.stats import norm

from worked_example import CURVE, CURVE_AGES, MOTHER_AGES, NAMES, PROBAND_AGE, exact_moments


BLUE = "#0072B2"       # Anna, on every slide that shows her
ORANGE = "#BE4A00"     # Liv
SLATE = "#536675"
EXAMPLE_SOURCE = "Illustrative families and incidence · report/talk/worked_example.py"


def add_opening(d):
    s = d.content(
        "Two cases at 50 have different family histories",
        sub="Both mothers were diagnosed, one at 40 and one at 70",
        beat="background", evidence="schematic",
        band="A case–control GWAS gives Anna and Liv the same phenotype: 1.",
        source=EXAMPLE_SOURCE,
        key_points=["The two families are unrelated.", "Hold on to the two mothers’ ages; we come back to them."],
        notes="Anna and Liv are illustrative. Each was diagnosed with the same disease at 50, and each has a mother who "
              "had it too. If we record only who was affected, the two families are identical. Anna’s mother was "
              "diagnosed at 40 and Liv’s mother at 70. Intuitively, an early diagnosis in a parent should tell us more "
              "about what the daughter inherited, and the rest of the talk is about how much more.\n\nElapsed time 1:00.",
    )
    top, bottom = d.body_box(sub=True, band=True)
    width = 4.3
    upper, lower = top + 0.22, bottom - 1.22
    for center, name, age, tone in zip((d.mx + d.cw * 0.25, d.mx + d.cw * 0.75), NAMES, MOTHER_AGES, ("blue", "orange")):
        x = center - width / 2
        d.rule(s, center, upper + 1.10, center, lower, color=d.look["gray"], width=2)
        d.box(s, x, upper, width, 1.10, f"**{name}’s mother**\nDiagnosed at {age}", tone=tone, size=22,
              small_rest=True, icon="user-round")
        d.box(s, x, lower, width, 1.10, f"**{name}**\nDiagnosed at {PROBAND_AGE}", tone=f"{tone}-tint", size=22,
              small_rest=True, icon="user-round")


def add_thresholds(d):
    s = d.content(
        "Age sets the bound on total liability",
        sub="By ages 40, 50 and 70, cumulative incidence is 2%, 5% and 10%",
        beat="method", evidence="schematic",
        link="So the second stage is where age enters: each record becomes a statement about liability.",
        source=EXAMPLE_SOURCE + " · Pedersen et al., Am J Hum Genet 2022",
        key_points=["An onset, a disease-free follow-up and a missing record say three different things.",
                    "In a register the curve is specific to sex and birth cohort."],
        notes="If 5% are diagnosed by age 50, a person diagnosed at 50 sits at the 95th percentile of liability, "
              "which is 1.645. Under the onset model of LT-FH++ an observed onset pins total liability to that value. "
              "Someone who is disease-free at 50 only gives us an upper bound, and a person with no record tells us "
              "nothing. Because incidence rises with age, a younger case gets a higher pin: Anna’s mother, diagnosed "
              "at 40, sits at 2.05, and Liv’s mother, at 70, sits at 1.28.\n\nElapsed time 6:10.",
    )
    top, bottom = d.body_box(sub=True)
    d.equation(s, d.mx + 0.12, top + 0.09, 5.3, 0.78, r"T(t)=\Phi^{-1}\!\left(1-K(t)\right)", size=24)
    d.symbols(s, d.mx + 5.78, top, d.cw - 5.78, [
        ("T(t)", "liability threshold at age t"),
        ("K(t)", "cumulative incidence by age t"),
        (r"\Phi^{-1}", "standard normal quantile"),
    ], size=17, sym_w=0.72, gap=0.07)
    y = top + 1.42
    height = bottom - y - 0.04
    fig, ax = d.new_figure(d.cw, height, layout=None)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.82, bottom=0.23)
    threshold = norm.isf(np.interp(PROBAND_AGE, CURVE_AGES, CURVE))
    ink = "#" + d.look["accent"]
    ax.grid(False)
    ax.axvline(threshold, color=SLATE, linestyle="--", linewidth=1.5)
    ax.text(threshold, 2.52, f"T(50) = {threshold:.3f}", ha="center", va="bottom", color=SLATE, weight="bold", fontsize=16)
    ax.plot(threshold, 2, "o", color=ink, markersize=11)
    for row, end in [(1, threshold), (0, 3.0)]:
        ax.annotate("", xy=(-3.0, row), xytext=(end, row),
                    arrowprops=dict(arrowstyle="<|-|>" if row == 0 else "-|>", linewidth=2.9, color=ink, shrinkA=0, shrinkB=0))
    ax.plot(threshold, 1, "o", color=ink, markerfacecolor="white", markersize=9, markeredgewidth=2)
    ax.set_yticks([2, 1, 0], ["Diagnosed at 50", "Disease-free through 50", "No record"])
    ax.set_ylim(-0.42, 2.6)
    ax.set_xlim(-3.12, 3.12)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("Total liability (SD units)", labelpad=7)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    path = d.save_figure(fig, "record_bounds.png")
    d.figure(s, path, d.mx, y, d.cw, height,
             alt="At age 50 an onset pins liability at 1.645, disease-free follow-up allows every lower value, and a missing record allows every value.")


def add_example(d):
    (own, family), (_, family_var) = exact_moments()
    family_sd = np.sqrt(family_var[0])
    s = d.content(
        "Earlier maternal onset raises Anna’s score",
        sub="Both women were diagnosed at 50; assumed heritability 0.5",
        beat="method", evidence="schematic",
        link="So what do the two mothers’ ages do to the two daughters? Here is the whole calculation on Anna and Liv.",
        band=f"With their mothers’ ages, the two women differ by {family[0] - family[1]:.2f} SD of liability.",
        source=EXAMPLE_SOURCE + ", checked against LTpred",
        key_points=["From her own onset alone, each woman scores the same.",
                    "Adding the mother separates them, and the earlier onset counts for more."],
        notes=f"On the left each woman is scored from her own onset, which is what ADuLT does: {own[0]:.3f} for both. On the right we add "
              f"the mother’s onset, as LT-FH++ does. Anna moves to {family[0]:.3f} and Liv to {family[1]:.3f}. The parent and "
              "child share half their additive genetic liability, so with a heritability of 0.5 their liabilities have "
              "covariance 0.25, and with two pinned onsets the Gaussian calculation is exact. The posterior SD is "
              f"{family_sd:.3f} for either woman: the score is an average over what she may have inherited, and a wide one.\n\nElapsed time 7:20.",
    )
    top, bottom = d.body_box(sub=True, band=True)
    height = bottom - top - 0.04
    fig, ax = d.new_figure(d.cw, height, layout=None)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.22, top=0.94)
    for i, (name, age, color, marker, style) in enumerate(zip(NAMES, MOTHER_AGES, (BLUE, ORANGE), ("o", "s"), ("-", "--"))):
        ax.plot([0, 1], [own[i], family[i]], linestyle=style, color=color, linewidth=2.8)
        ax.plot(1, family[i], marker=marker, markersize=10, color=color)
        ax.annotate(f"{name}   {family[i]:.3f}\nMother diagnosed at {age}", (1, family[i]), xytext=(12, 0),
                    textcoords="offset points", va="center", color=color, fontsize=16)
    ax.plot(0, own[0], marker="o", markersize=10, color=SLATE)
    ax.annotate(f"Both   {own[0]:.3f}", (0, own[0]), xytext=(10, -5), textcoords="offset points", va="top",
                fontsize=16, color=SLATE)
    ax.set_xlim(-0.15, 1.69)
    ax.set_ylim(0.76, 1.10)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1])
    ax.set_ylabel("Posterior mean genetic liability\n(total-liability SD units)", labelpad=12)
    ax.set_xticks([0, 1], ["Own onset\n(ADuLT)", "Own and maternal onsets\n(LT-FH++)"])
    ax.tick_params(axis="x", length=0, pad=9)
    path = d.save_figure(fig, "family_scores.png")
    d.figure(s, path, d.mx, top, d.cw, height,
             alt=f"Each woman scores {own[0]:.3f} from her own onset. Adding the maternal onset gives Anna {family[0]:.3f} and Liv {family[1]:.3f}.")


def add_encodings(d):
    k50 = float(np.interp(PROBAND_AGE, CURVE_AGES, CURVE))
    lifetime = float(CURVE[-1])
    t50, t_life = norm.isf(k50), norm.isf(lifetime)
    later = (lifetime - k50) / ((1 - lifetime) + (lifetime - k50))    # a control at 50 who is diagnosed later
    s = d.content(
        "The encodings differ in what a record may say",
        sub="One case and one control at age 50, as each method reads them",
        beat="method", evidence="schematic",
        link="But pinning an onset is one choice among several, and the published methods choose differently.",
        addresses="LT-FH ignores ages, LT-FH++ trusts every onset age and PA-FGRS trusts none",
        band="The family model is shared; only the bounds and their weights differ.",
        source=EXAMPLE_SOURCE + " · methods as cited on slide 4",
        key_points=["Read each row as the liabilities that the record leaves possible.",
                    "The analyst chooses the row; the solver is the same."],
        notes="LT-FH uses one lifetime threshold: a case lies above it and a control below it, whatever their ages. "
              "LT-FH++ and ADuLT pin a case at the threshold of her onset age and bound a control by the threshold of "
              "his current age. PA-FGRS keeps the lifetime threshold for cases and treats a control who is still at risk "
              f"as a mixture: in this example, {later:.0%} of the people who are disease-free at 50 are diagnosed later. Which row "
              "is right depends on how closely onset age follows liability for the disease at hand, and we return to "
              "that under the limits. In LTpred the choice is an argument to one function.\n\nElapsed time 8:40.",
    )
    top, bottom = d.body_box(sub=True, band=True)
    height = bottom - top - 0.04
    fig, axes = d.new_figure(d.cw, height, ncols=2, layout=None)
    fig.subplots_adjust(left=0.215, right=0.985, top=0.80, bottom=0.21, wspace=0.07)
    ink = "#" + d.look["accent"]
    rows = ["LT-FH", "LT-FH++ and ADuLT", "PA-FGRS"]

    def span(ax, start, end, row, **style):
        ax.annotate("", xy=(end, row), xytext=(start, row),
                    arrowprops=dict(arrowstyle="-|>", linewidth=2.9, color=ink, shrinkA=0, shrinkB=0, **style))
        ax.plot(start, row, "o", color=ink, markerfacecolor="white", markersize=9, markeredgewidth=2, zorder=4)

    for ax, heading in zip(axes, ("Diagnosed at 50", "Disease-free at 50")):
        ax.grid(False)
        ax.axvline(t_life, color=SLATE, linestyle="--", linewidth=1.3)
        ax.axvline(t50, color=SLATE, linestyle=":", linewidth=1.5)
        ax.set_title(heading, loc="left", fontsize=18, fontweight="bold", color="#" + d.look["navy"], pad=30)
        ax.set_xlim(-3.12, 3.12)
        ax.set_ylim(-0.5, 2.5)
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
        ax.set_xlabel("Total liability (SD units)", labelpad=7)
        ax.set_yticks([2, 1, 0], rows if ax is axes[0] else [])
        ax.tick_params(axis="y", length=0, pad=9)
        ax.spines["left"].set_visible(False)
        ax.text(t_life - 0.08, 2.56, "lifetime", ha="right", va="bottom", color=SLATE, fontsize=14)
        ax.text(t50 + 0.08, 2.56, "T(50)", ha="left", va="bottom", color=SLATE, fontsize=14)
    case, control = axes
    span(case, t_life, 3.0, 2)
    case.plot(t50, 1, "o", color=ink, markersize=11)
    span(case, t_life, 3.0, 0)
    span(control, t_life, -3.0, 2)
    span(control, t50, -3.0, 1)
    control.annotate("", xy=(3.0, 0), xytext=(t_life, 0),
                     arrowprops=dict(arrowstyle="-|>", linewidth=2.9, color=ink, alpha=0.35, shrinkA=0, shrinkB=0))
    span(control, t_life, -3.0, 0)
    control.text(-0.9, 0.2, f"weight {1 - later:.2f}", ha="center", va="bottom", color=ink, fontsize=14)
    control.text(2.1, 0.2, f"{later:.2f}", ha="center", va="bottom", color=ink, fontsize=14)
    path = d.save_figure(fig, "encoding_bounds.png")
    d.figure(s, path, d.mx, top, d.cw, height,
             alt="LT-FH places a case above and a control below the lifetime threshold. LT-FH++ and ADuLT pin the case at the "
                 "age-50 threshold and bound the control below it. PA-FGRS places the case above the lifetime threshold and "
                 "splits the control between staying below it and crossing it later.")


def add_takehome(d):
    (_, family), _ = exact_moments()
    s = d.content(
        "Anna and Liv now have different scores",
        sub="What enters the score depends on what the score is for",
        beat="takehome",
        link="So, back to the two women who were both a 1 in the case–control analysis.",
        band="The use decides whose records enter the score, and up to which date.",
        source="LTpred v0.8.5 · docs/quickstart.md · docs/tutorial.md · github.com/bvilhjal/ltpred",
        key_points=["For a GWAS the proband’s own diagnosis belongs in the score.",
                    "For prediction it does not, and no relative’s record may come from the future."],
        notes=f"With their mothers’ ages in the model, Anna scores {family[0]:.2f} and Liv {family[1]:.2f}. Those are GWAS "
              "phenotypes: they use each woman’s own diagnosis. If we instead want to rank people for future risk, we "
              "withhold the person’s own status and censor every relative at the prediction date, so that a mother’s "
              "later diagnosis cannot leak into an earlier prediction. If her records only start next year, pass her entry age. She then supplies no phenotype today. A risk in percent needs a further step, which is "
              "calibration against observed outcomes. The package and the method papers are cited in CITATION.cff.\n\nElapsed time 22:10.",
    )
    top, bottom = d.body_box(sub=True, band=True)
    left_w, right_x = 3.9, d.mx + 5.6
    mid = (top + bottom) / 2
    rows_y = (mid - 1.42, mid + 0.22)
    for y, name, age, score, tone in zip(rows_y, NAMES, MOTHER_AGES, family, ("blue", "orange")):
        d.box(s, d.mx + 0.1, y, left_w, 1.2, f"**{name}: {score:.2f}**\nMother diagnosed at {age}", tone=tone, size=22,
              small_rest=True, icon="user-round")
    uses = [("GWAS phenotype", "Own diagnosis and relatives’ records", "teal", "dna"),
            ("Prediction at a date", "Own status withheld; relatives as known then", "gray", "calendar")]
    for y, (title, detail, tone, icon) in zip(rows_y, uses):
        d.box(s, right_x, y, d.mx + d.cw - right_x - 0.1, 1.2, f"**{title}**\n{detail}", tone=tone, size=21,
              small_rest=True, icon=icon)
    d.arrow(s, d.mx + 0.1 + left_w + 0.2, mid, right_x - 0.2, mid, color=d.look["gray"], width=2.5)
