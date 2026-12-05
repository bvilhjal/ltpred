"""Opening family example and personalised liability bounds."""

import numpy as np
from scipy.stats import norm

from worked_example import CURVE, CURVE_AGES, MOTHER_AGES, NAMES, PROBAND_AGE, exact_scores


BLUE = "#0072B2"
ORANGE = "#BE4A00"
SLATE = "#536675"


def add_opening(d):
    s = d.content(
        "Two cases at 50 have different family histories",
        sub="Figure 1. Both mothers were diagnosed. Their ages at diagnosis differ.",
        beat="background", evidence="schematic",
        link="So start with the record we already use for association studies.",
        band="Both women and both mothers have the same binary case status.",
        source="Illustrative families constructed for this talk. Reproduce the example with worked_example.py.",
        key_points=["The two families are unrelated.", "The question is what their mothers’ ages add."],
        notes="Anna and Liv are illustrative index cases. Each received the same diagnosis at age 50. "
              "Their mothers both had it too. We lose one detail when we record only who was affected. "
              "Anna’s mother was diagnosed at 40 and Liv’s mother at 70. Under a common onset curve, "
              "we would expect the first observation to suggest a higher familial liability. 0.55",
    )
    top, bottom = d.body_box(sub=True, band=True)
    width = 4.3
    centers = [d.mx + d.cw * 0.25, d.mx + d.cw * 0.75]
    top_y = top + 0.22
    lower_y = bottom - 1.22
    for center, name, age, tone in zip(centers, NAMES, MOTHER_AGES, ("blue", "orange")):
        x = center - width / 2
        d.rule(s, center, top_y + 1.10, center, lower_y, color=d.look["gray"], width=2)
        d.box(s, x, top_y, width, 1.10, f"**{name}’s mother**\nDiagnosed at {age}",
              tone=tone, size=22, small_rest=True)
        d.box(s, x, lower_y, width, 1.10, f"**{name}**\nDiagnosed at {PROBAND_AGE}",
              tone="gray", size=22, small_rest=True)


def add_example(d):
    s = d.content(
        "The earlier maternal diagnosis raises the score",
        sub="Figure 2. Both women were diagnosed at 50. Assumed heritability is 0.50.",
        beat="method", evidence="schematic",
        link="So we can calculate what each observation contributes in these two families.",
        source="Illustrative inputs and exact Gaussian calculation in worked_example.py, checked with LTpred.",
        key_points=["Both women have the same age at onset and start at the same score.",
                    "The earlier maternal onset contributes more under the assumed incidence curve."],
        notes="The left points use only the index person’s onset. The right points add her mother's onset. "
              "We set liability-scale heritability to 0.50 and assume no shared environmental component. "
              "Our illustrative incidence reaches 2%, 5% and 10% at ages 40, 50 and 70, respectively. "
              "The parent–offspring relationship is one half. With two exact onset pins, Gaussian "
              "conditioning gives these means exactly. The posterior SD for each familial score is 0.483. "
              "The vertical axis gives genetic liability in standard deviations of total liability. 2.50",
    )
    top, bottom = d.body_box(sub=True)
    height = bottom - top - 0.04
    fig, ax = d.new_figure(d.cw, height, layout=None)
    fig.subplots_adjust(left=0.15, right=0.98, bottom=0.22, top=0.94)
    own, family = exact_scores()
    for i, (name, age, color, marker, style) in enumerate(
        zip(NAMES, MOTHER_AGES, (BLUE, ORANGE), ("o", "s"), ("-", "--"))
    ):
        ax.plot([0, 1], [own[i], family[i]], linestyle=style, color=color, linewidth=2.8)
        ax.plot(1, family[i], marker=marker, markersize=10, color=color)
        ax.annotate(f"{name}   {family[i]:.3f}\nMother diagnosed at {age}",
                    (1, family[i]), xytext=(12, 0), textcoords="offset points",
                    va="center", color=color, fontsize=16)
    ax.plot(0, own[0], marker="o", markersize=10, color=SLATE)
    ax.annotate(f"Both   {own[0]:.3f}", (0, own[0]), xytext=(10, -5),
                textcoords="offset points", va="top", fontsize=16, color=SLATE)
    ax.set_xlim(-0.15, 1.69)
    ax.set_ylim(0.76, 1.10)
    ax.set_yticks([0.8, 0.9, 1.0, 1.1])
    ax.set_ylabel("Posterior mean genetic liability\n(total-liability SD units)", labelpad=12)
    ax.set_xticks([0, 1], ["Own onset\nADuLT", "Own and maternal onsets\nLT-FH++"])
    ax.tick_params(axis="x", length=0, pad=9)
    path = d.save_figure(fig, "family_scores.png")
    d.figure(s, path, d.mx, top, d.cw, height,
             alt="Each woman scores 0.822 from her own onset. Adding maternal onset gives Anna 1.041 and Liv 0.938.")


def add_thresholds(d):
    s = d.content(
        "Age at follow-up sets a liability threshold",
        sub="Figure 3. By ages 40, 50 and 70, cumulative incidence is 2%, 5% and 10%.",
        beat="method", evidence="schematic",
        link="Because the calculation uses ages, each record needs an age-specific threshold.",
        source="Illustrative incidence. LTpred docs/algorithm.md and docs/data-preparation.md. "
               "Pedersen et al., Am J Hum Genet 2022.",
        key_points=["Thresholds depend on the appropriate population incidence curve.",
                    "A recorded onset, an unaffected follow-up and a missing record each have different bounds."],
        notes="At age 50, 5% diagnosed puts the threshold at the 95th percentile, or 1.645. "
              "An exact onset pins total liability to that value under the deterministic onset model. "
              "Someone disease-free through 50 supplies an upper bound. With no record, every liability "
              "is compatible. Younger cases receive higher onset pins on an increasing incidence curve. "
              "Use population curves for the relevant sex and birth cohort in a register analysis. 4.00",
    )
    top, bottom = d.body_box(sub=True)
    d.equation(s, d.mx + 0.12, top + 0.09, 5.3, 0.78,
               r"T(a)=\Phi^{-1}\!\left(1-K(a)\right) \qquad (2)", size=24)
    d.symbols(s, d.mx + 5.78, top, d.cw - 5.78, [
        ("T(a)", "liability threshold at age a"),
        ("K(a)", "cumulative incidence by age a"),
        (r"\Phi^{-1}", "standard normal quantile"),
    ], size=17, sym_w=0.72, gap=0.07)
    y = top + 1.42
    height = bottom - y - 0.04
    fig, ax = d.new_figure(d.cw, height, layout=None)
    fig.subplots_adjust(left=0.26, right=0.96, top=0.82, bottom=0.23)
    threshold = norm.isf(np.interp(PROBAND_AGE, CURVE_AGES, CURVE))
    bounds_color = "#" + d.look["accent"]
    ax.grid(False)
    ax.axvline(threshold, color=SLATE, linestyle="--", linewidth=1.5)
    ax.text(threshold, 2.52, f"T(50) = {threshold:.3f}", ha="center",
            va="bottom", color=SLATE, weight="bold", fontsize=16)
    ax.plot(threshold, 2, "o", color=bounds_color, markersize=11)
    for row, end in [(1, threshold), (0, 3.0)]:
        ax.annotate("", xy=(-3.0, row), xytext=(end, row),
                    arrowprops=dict(arrowstyle="<|-|>" if row == 0 else "-|>",
                                    linewidth=2.9, color=bounds_color, shrinkA=0, shrinkB=0))
    ax.plot(threshold, 1, "o", color=bounds_color, markerfacecolor="white", markersize=9,
            markeredgewidth=2)
    ax.set_yticks([2, 1, 0], ["Diagnosed at 50", "Disease-free through 50", "No record"])
    ax.set_ylim(-0.42, 2.6)
    ax.set_xlim(-3.12, 3.12)
    ax.set_xticks([-3, -2, -1, 0, 1, 2, 3])
    ax.set_xlabel("Total liability (SD units)", labelpad=7)
    ax.tick_params(axis="y", length=0, pad=7)
    ax.spines["left"].set_visible(False)
    path = d.save_figure(fig, "record_bounds.png")
    d.figure(s, path, d.mx, y, d.cw, height,
             alt="At age 50 an exact onset pins liability at 1.645, disease-free follow-up leaves all lower values possible, and a missing record leaves the entire line possible.")
