"""Build the overview's figures and LaTeX numbers from retained evidence.

Run from the checkout with NumPy, SciPy and Matplotlib installed. On the
same plotting stack, unchanged inputs produce byte-identical figures.

The figures are drawn at their printed size: 183 mm wide, lettering of
5-7 pt in one sans-serif family, 8 pt bold panel letters and strokes of
0.25-1 pt. Include them in LaTeX without scaling.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec  # noqa: E402
from matplotlib.patches import Circle, Polygon, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import norm, t  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmarks"
EVID = HERE / "evidence"
FIG = HERE / "figures"
TAB = HERE / "tables"

BLUE = "#1B4F72"
ORANGE = "#A64927"
TEAL = "#2B7A78"
GREY = "#687984"
MUTED_BLUE = "#7EA3B8"
SOFT = "#EAF0F4"
GRID = "#DCE5EB"
TEXT = "#222D35"

WIDTH = 183 / 25.4        # printed width in inches (two journal columns)
LABEL, SMALL, LETTER = 7.0, 6.0, 8.0


def _sans():
    for family in ("Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(font_manager.FontProperties(family=family), fallback_to_default=False)
            return family
        except ValueError:
            continue
    return "DejaVu Sans"


SANS = _sans()
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [SANS],
    "mathtext.fontset": "custom", "mathtext.rm": SANS, "mathtext.it": f"{SANS}:italic",
    "mathtext.bf": f"{SANS}:bold", "mathtext.sf": SANS,
    "font.size": LABEL, "axes.labelsize": LABEL, "axes.titlesize": LABEL,
    "xtick.labelsize": SMALL, "ytick.labelsize": SMALL, "legend.fontsize": SMALL,
    "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.linewidth": 0.5,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "lines.linewidth": 1.0, "lines.markersize": 3.0, "patch.linewidth": 0.5,
    "axes.unicode_minus": True,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def row_figure(height, width_ratios):
    """One row of panels on a 183 mm page, with room above for the panel letters."""
    fig, axes = plt.subplots(1, len(width_ratios), figsize=(WIDTH, height),
                             gridspec_kw={"width_ratios": width_ratios}, layout="constrained")
    fig.get_layout_engine().set(rect=(0.0, 0.0, 1.0, 1.0 - 13 / 72 / height), wspace=0.07)
    return fig, axes


def panel(ax, letter, heading):
    """Register a panel letter and its short heading; save() places them."""
    ax.panel_label = (letter, heading)


def label_panels(fig):
    """Bold 8 pt letters at each panel's left edge, on one line across the row."""
    labelled = [ax for ax in fig.axes if hasattr(ax, "panel_label")]
    if not labelled:
        return
    fig.draw_without_rendering()
    fig.set_layout_engine("none")
    width, height = fig.bbox.width, fig.bbox.height
    y = max(ax.get_window_extent().y1 for ax in labelled) / height + 5 / 72 / fig.get_figheight()
    for ax in labelled:
        letter, heading = ax.panel_label
        x = ax.get_tightbbox().x0 / width
        fig.text(x, y, letter, fontsize=LETTER, fontweight="bold", ha="left", va="baseline", gid="panel-label")
        fig.text(x + 10 / 72 / fig.get_figwidth(), y, heading, fontsize=LABEL, ha="left", va="baseline")


def rows(name):
    with (BENCH / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    label_panels(fig)
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)


def fmt_int(value):
    return f"{int(round(value)):,}".replace(",", "{,}")


def wilson_ci(k, n, z=1.959963984540054):
    """Wilson score interval for k successes in n trials (proportions)."""
    k = np.asarray(k, dtype=float)
    n = np.asarray(n, dtype=float)
    p = np.divide(k, n, where=n > 0, out=np.full_like(k, np.nan))
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n)) / denom
    return centre - half, centre + half


def category_axis(ax, positions, labels):
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for pos in positions:
        ax.axhline(pos, color=GRID, lw=0.6, zorder=0)


def _pa_nuclear_mean(rels, h2=0.5):
    """Sequential Pearson-Aitken estimate for a nuclear family (own status withheld).

    Matches ltpred.estimate_liability(..., method='pa') to machine precision for
    additive noninbred nuclear pedigrees with roles in {'m', 'f', 's1'}.
    """
    n = len(rels)
    if n == 0:
        return 0.0
    cov = np.zeros((n + 1, n + 1), dtype=float)
    cov[0, 0] = h2
    roles = [r for r, _, _ in rels]
    for i, r_i in enumerate(roles, start=1):
        cov[i, i] = 1.0
        cov[0, i] = cov[i, 0] = 0.5 * h2
        for j, r_j in enumerate(roles[:i - 1], start=1):
            pair = {r_i, r_j}
            kin = 0.0 if pair == {"m", "f"} else 0.5
            cov[i, j] = cov[j, i] = kin * h2
    mu = np.zeros(n + 1, dtype=float)

    order = sorted(range(n), key=lambda idx: 0 if rels[idx][1] == rels[idx][2] else 1)
    for idx in order:
        k = idx + 1
        lo, hi = rels[idx][1], rels[idx][2]
        v = cov[k, k]
        s = np.sqrt(v)
        if lo == hi:
            new_m, new_v = lo, 0.0
        else:
            a = -np.inf if np.isneginf(lo) else (lo - mu[k]) / s
            b = np.inf if np.isposinf(hi) else (hi - mu[k]) / s
            fa = 0.0 if np.isneginf(a) else norm.pdf(a)
            fb = 0.0 if np.isposinf(b) else norm.pdf(b)
            z_prob = norm.cdf(b) - norm.cdf(a)
            lam = (fa - fb) / z_prob
            afa = 0.0 if np.isneginf(a) else a * fa
            bfb = 0.0 if np.isposinf(b) else b * fb
            new_m = mu[k] + s * lam
            new_v = v * (1.0 + (afa - bfb) / z_prob - lam * lam)
        gain = cov[:, k] / v
        mu = mu + gain * (new_m - mu[k])
        cov = cov - np.outer(gain, cov[k, :]) * (1.0 - new_v / v)
    return float(mu[0])


def fig_concept(num):
    """Analytical construction: pedigree -> threshold curve + N(0,1) -> posterior scores."""
    h2, k_life, mid, slope = 0.5, 0.10, 60.0, 1.0 / 8.0

    def cip(age):
        return k_life / (1.0 + np.exp((mid - age) * slope))

    def thr(age):
        return norm.isf(cip(age))

    fig = plt.figure(figsize=(WIDTH, 2.50))
    ax_a = fig.add_axes([0.005, 0.10, 0.235, 0.76])
    ax_b = fig.add_axes([0.315, 0.16, 0.225, 0.70])
    ax_d = fig.add_axes([0.543, 0.16, 0.062, 0.70], sharey=ax_b)
    ax_c = fig.add_axes([0.795, 0.16, 0.185, 0.70])

    # Panel a: Pedigree diagram (equal aspect so circles are true circles)
    ax_a.set_xlim(0, 10)
    ax_a.set_ylim(0, 10.2)
    ax_a.set_aspect("equal")
    ax_a.axis("off")
    panel(ax_a, "a", "Family records")

    ax_a.plot([2.5, 7.5], [7.0, 7.0], color=BLUE, lw=1.0, zorder=1)
    ax_a.plot([5.0, 5.0], [7.0, 5.0], color=BLUE, lw=1.0, zorder=1)
    ax_a.plot([2.5, 7.5], [5.0, 5.0], color=BLUE, lw=1.0, zorder=1)
    ax_a.plot([2.5, 2.5], [5.0, 3.65], color=BLUE, lw=1.0, zorder=1)
    ax_a.plot([7.5, 7.5], [5.0, 3.85], color=BLUE, lw=1.0, zorder=1)

    ax_a.add_patch(Circle((2.5, 7.0), 0.72, facecolor=ORANGE, edgecolor=ORANGE, lw=1.0, zorder=3))
    ax_a.add_patch(Rectangle((6.8, 6.28), 1.4, 1.44, facecolor="white", edgecolor=BLUE, lw=1.0, zorder=3))
    ax_a.add_patch(Circle((2.5, 2.95), 0.72, facecolor=SOFT, edgecolor=BLUE, lw=1.0, zorder=3))
    ax_a.add_patch(Polygon([[7.5, 3.8], [8.35, 2.95], [7.5, 2.1], [6.65, 2.95]],
                           closed=True, facecolor="white", edgecolor=BLUE, lw=1.0, zorder=3))
    ax_a.add_patch(Polygon([[7.5, 3.4], [7.95, 2.95], [7.5, 2.5], [7.05, 2.95]],
                           closed=True, facecolor=BLUE, edgecolor="none", zorder=4))

    ax_a.text(2.5, 8.05, "Mother\ndiagnosed at 52", ha="center", va="bottom", fontsize=7.0, color=ORANGE, fontweight="bold")
    ax_a.text(7.5, 8.05, "Father\nno record", ha="center", va="bottom", fontsize=7.0, color=GREY)
    ax_a.text(2.5, 1.9, "Sibling\ndisease-free at 33", ha="center", va="top", fontsize=7.0, color=BLUE)
    ax_a.text(7.5, 1.9, "Proband\nscored here", ha="center", va="top", fontsize=7.0, color=TEXT, fontweight="bold")

    # Panel b: Exact threshold curve linked to N(0,1)
    ages = np.linspace(22.0, 85.0, 260)
    t_curve = thr(ages)
    t33, t52, tinf = float(thr(33.0)), float(thr(52.0)), float(norm.isf(k_life))

    ax_b.plot(ages, t_curve, color=BLUE, lw=1.0, zorder=3)
    ax_b.axhline(tinf, color=GREY, lw=0.7, ls=":", zorder=1)
    ax_b.text(84.0, tinf - 0.15, r"$T(\infty)=1.28$", ha="right", va="top", fontsize=6.5, color=GREY)

    ax_b.plot([33, 33], [-1.5, t33], color=BLUE, lw=0.6, ls="--", alpha=0.5, zorder=1)
    ax_b.annotate("", xy=(33, 0.85), xytext=(33, t33 - 0.08),
                  arrowprops=dict(arrowstyle="-|>", color=BLUE, lw=1.0, mutation_scale=8))
    ax_b.plot(33, t33, "o", ms=3.4, mfc="white", mec=BLUE, mew=1.0, zorder=5)
    ax_b.text(35.0, t33 + 0.10, f"Age 33\n$L<{t33:.2f}$", fontsize=6.6, color=BLUE, va="bottom")

    ax_b.plot([52, 52], [-1.5, t52], color=ORANGE, lw=0.6, ls="--", alpha=0.55, zorder=1)
    ax_b.plot([52, 85], [t52, t52], color=ORANGE, lw=0.6, ls="--", alpha=0.55, zorder=1)
    ax_b.plot(52, t52, "o", ms=3.7, color=ORANGE, zorder=5)
    ax_b.text(53.5, t52 + 0.12, f"Age 52\n$L={t52:.2f}$", fontsize=6.6, color=ORANGE, va="bottom", fontweight="bold")

    ax_b.set(xlim=(22, 85), ylim=(-1.5, 3.65), xlabel="Age (years)", ylabel="Liability (SD units)")
    ax_b.set_xticks([33, 52, 70])
    ax_b.set_yticks([-1, 0, 1, 2, 3])
    panel(ax_b, "b", "Threshold and liability")

    l_grid = np.linspace(-1.5, 3.65, 300)
    pdf = norm.pdf(l_grid)
    ax_d.plot(pdf, l_grid, color=GREY, lw=0.95, zorder=3)
    observed = l_grid <= t33
    ax_d.fill_betweenx(l_grid[observed], 0, pdf[observed], color=SOFT, zorder=1)
    ax_d.plot([0, norm.pdf(t52)], [t52, t52], color=ORANGE, lw=0.95, zorder=4)
    ax_d.plot(norm.pdf(t52), t52, "o", ms=2.8, color=ORANGE, zorder=5)
    ax_d.set_xlim(0, 0.46)
    ax_d.set_xticks([])
    ax_d.spines["bottom"].set_visible(False)
    ax_d.spines["left"].set_color(GRID)
    ax_d.tick_params(axis="y", left=False, labelleft=False)
    ax_d.text(0.10, 3.58, "N(0, 1)", ha="left", va="top", fontsize=SMALL, color=GREY)

    # Panel c: Posterior genetic liability across concrete family histories
    scenarios = [
        ("Both parents diagnosed at 52", [("m", t52, t52), ("f", t52, t52)], BLUE),
        ("Mother diagnosed at 42", [("m", float(thr(42)), float(thr(42)))], BLUE),
        ("Family in a", [("m", t52, t52), ("s1", -np.inf, t33)], ORANGE),
        ("Mother diagnosed at 70", [("m", float(thr(70)), float(thr(70)))], BLUE),
        ("No family records", [], GREY),
        ("Parents and sibling disease-free", [("m", -np.inf, float(thr(70))),
                                   ("f", -np.inf, float(thr(70))),
                                   ("s1", -np.inf, float(thr(40)))], MUTED_BLUE),
    ]
    vals = [_pa_nuclear_mean(rels, h2=h2) for _, rels, _ in scenarios]
    ypos = np.arange(len(scenarios))[::-1]
    category_axis(ax_c, ypos, [lbl for lbl, _, _ in scenarios])
    ax_c.axvline(0.0, color=GREY, lw=0.75, ls="--", zorder=1)
    for y, val, (_, _, col) in zip(ypos, vals, scenarios):
        ax_c.hlines(y, 0.0, val, color=col, lw=1.0, zorder=2)
        ax_c.plot(val, y, "o", ms=3.6, color=col, mec="white", mew=0.4, zorder=3)
        lbl_txt = f"{val:+.2f}".replace("-", "\u2212") if abs(val) >= 0.005 else "0.00"
        ax_c.annotate(lbl_txt, (max(val, 0.0), y), xytext=(4.5, 0), textcoords="offset points",
                      va="center", ha="left", fontsize=6.9,
                      fontweight="bold" if col == ORANGE else "normal",
                      color=col if col == ORANGE else TEXT)
    ax_c.set(xlim=(-0.18, 1.32), ylim=(-0.6, len(scenarios) - 0.4),
             xlabel="Posterior mean genetic liability")
    ax_c.xaxis.set_major_locator(FixedLocator([0.0, 0.5, 1.0]))
    panel(ax_c, "c", "Proband score by family history")

    num["concepttsib"] = f"{t33:.2f}"
    num["concepttmom"] = f"{t52:.2f}"
    num["conceptpanela"] = f"{vals[2]:.2f}"
    num["conceptearly"] = f"{vals[1]:.2f}"
    num["conceptlate"] = f"{vals[3]:.2f}"
    num["conceptboth"] = f"{vals[0]:.2f}"
    num["conceptundiag"] = f"{vals[5]:.2f}"
    save(fig, "overview_concept.pdf")


def fig_demo(num, demo):
    sc, stg = demo["scatter"], demo["stages"]
    cip, gwas, prediction, fit = (stg[key] for key in ("cip", "gwas_scores", "prediction_scores", "fit_h2"))
    fig, (a, b, c) = row_figure(2.45, [1.0, 1.0, 1.0])

    # Panel a: incidence curve + age-40 landmark
    ages = np.array(sc["cip_age"])
    true_pct = 100 * np.array(sc["cip_true"])
    est_pct = 100 * np.array(sc["cip_est"])
    a.axvspan(40, 70, color=SOFT, alpha=0.75, zorder=0)
    a.axvline(40, color=GREY, lw=0.7, ls=":", zorder=1)
    a.plot(ages, true_pct, color=GREY, lw=1.0, ls="--", label="Generating curve", zorder=2)
    a.plot(ages, est_pct, color=BLUE, lw=1.0, label="Historical KM", zorder=3)
    a.text(56.0, 0.35, "Prospective\n(40–70)", fontsize=6.4, color=GREY, ha="center", va="bottom")
    a.text(2.5, 5.5, f"Max. gap\n{100 * cip['max_abs_error_to_70']:.2f} pp",
           fontsize=6.9, color=BLUE, fontweight="bold")
    a.set(xlim=(0, 70), ylim=(0, 9.2), xlabel="Age (years)", ylabel="Cumulative incidence (%)")
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.legend(loc="upper left", handlelength=1.3, labelspacing=0.28, fontsize=6.8)
    panel(a, "a", "Historical incidence")

    # Panel b: GWAS score vs true liability + binned calibration overlay
    truth = np.array(sc["truth"])
    score = np.array(sc["score"])
    case = np.array(sc["case"], dtype=bool)
    lo_b, hi_b = min(score.min(), -0.6), max(score.max(), 2.0)
    b.plot([lo_b, hi_b], [lo_b, hi_b], color=GREY, lw=0.8, ls="--", zorder=1)
    b.scatter(score[~case], truth[~case], s=4, color="#B8C4CC", alpha=0.45, linewidths=0,
              label="Undiagnosed", zorder=2)
    b.scatter(score[case], truth[case], s=6, color=BLUE, alpha=0.55, linewidths=0,
              label="Diagnosed", zorder=3)

    edges = np.quantile(score, np.linspace(0.0, 1.0, 9))
    bx, by, bci = [], [], []
    for i in range(len(edges) - 1):
        mask = (score >= edges[i]) & (score <= edges[i + 1] if i == len(edges) - 2 else score < edges[i + 1])
        if mask.sum() >= 5:
            bx.append(score[mask].mean())
            by.append(truth[mask].mean())
            bci.append(1.96 * truth[mask].std(ddof=1) / np.sqrt(mask.sum()))
    b.errorbar(bx, by, yerr=bci, fmt="o", ms=2.6, lw=0.9, capsize=1.5,
               color=ORANGE, mec="white", mew=0.35, label="Bin mean, 95% CI", zorder=5)
    b.text(0.04, 0.96,
           f"All {gwas['probands']:,} people\n"
           f"$r = {gwas['corr_truth']:.2f}$\nSlope = {gwas['slope_truth_on_score']:.3f}",
           transform=b.transAxes, va="top", ha="left", fontsize=6.8,
           bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRID, lw=0.6))
    b.set(xlabel="LTpred GWAS score", ylabel="True genetic liability")
    b.legend(loc="lower right", markerscale=1.2, handletextpad=0.22, labelspacing=0.22, fontsize=6.5)
    panel(b, "b", "GWAS phenotype")

    # Panel c: Prospective deciles with Wilson 95% CIs
    people = np.array(prediction["decile_people"])
    cases = np.array(prediction["decile_cases"])
    rates = 100.0 * cases / people
    lo_ci, hi_ci = wilson_ci(cases, people)
    yerr = np.vstack([rates - 100.0 * lo_ci, 100.0 * hi_ci - rates])
    deciles = np.arange(1, 11)
    c.errorbar(deciles, rates, yerr=yerr, fmt="o", color=BLUE, ms=2.8, elinewidth=0.75, capsize=1.8, zorder=3)
    overall = 100.0 * cases.sum() / people.sum()
    c.axhline(overall, color=GREY, lw=0.9, ls="--", zorder=1)
    c.annotate(f"Overall {overall:.1f}%", xy=(1.0, overall), xytext=(0, 3),
               textcoords="offset points", fontsize=6.8, color=GREY)
    c.text(1, rates[0] + yerr[1, 0] + 0.45, f"{rates[0]:.1f}%", ha="center", va="bottom", fontsize=6.7, color=TEXT)
    c.text(10, rates[-1] + yerr[1, -1] + 0.45, f"{rates[-1]:.1f}%", ha="center", va="bottom",
           fontsize=6.9, fontweight="bold", color=BLUE)
    c.text(0.05, 0.95, f"AUC = {prediction['auc_future']:.2f}",
           transform=c.transAxes, va="top", ha="left", fontsize=6.8,
           bbox=dict(boxstyle="round,pad=0.22", fc="white", ec=GRID, lw=0.6))
    c.set(xticks=[1, 5, 10], xlim=(0.2, 10.8), ylim=(0, 19.5), xlabel="Score decile at age 40", ylabel="Diagnosed by age 70 (%)")
    c.yaxis.set_major_locator(MultipleLocator(5))
    panel(c, "c", "Age-40 risk ranking")
    save(fig, "overview_demo.pdf")

    p = demo["provenance"]
    num.update({
        "demopeople": fmt_int(demo["register"]["people"]), "democases": fmt_int(demo["register"]["cases"]),
        "demoref": fmt_int(cip["reference_people"]), "demociperr": f"{100 * cip['max_abs_error_to_70']:.2f}",
        "demogwassecs": f"{gwas['seconds']:.1f}", "demorel": fmt_int(gwas["median_relatives"]),
        "demogwascorr": f"{gwas['corr_truth']:.2f}", "democasecorr": f"{gwas['corr_case_status_truth']:.2f}",
        "demoslope": f"{gwas['slope_truth_on_score']:.3f}", "demopredn": fmt_int(prediction["probands"]),
        "demoauc": f"{prediction['auc_future']:.2f}", "demotop": f"{rates[-1]:.1f}",
        "demobottom": f"{rates[0]:.1f}", "demooverall": f"{overall:.1f}",
        "demoratio": f"{rates[-1] / rates[0]:.1f}",
        "demofitn": fmt_int(fit["families"]), "demofith": f"{fit['h2_est']:.2f}",
        "democommit": p["git_commit"][:7], "demorun": p["run_id"], "demoseed": str(p["seed"]),
        "demoload": f"{p['load_avg_1min']:.1f}",
        "demothreads": str(p["numba_threads"]),
        "demosoft": (f"Python {p['python']}, NumPy {p['numpy']}, SciPy {p['scipy']}, "
                     f"Numba {p['numba']} and phensim {p['phensim']}"),
    })


def fig_speed(num, demo):
    one = rows("bench_ltfhplus_compare_1thread_20261206.csv")
    archived = rows("bench_ltfhplus_compare_1thread.csv")
    stale = rows("bench_ltfhplus_compare_1thread_20261206_oldcontract.csv")
    scale = [r for r in rows("bench_scaling.csv") if r["axis"] == "family_size"]
    pop = sorted((r for r in rows("bench_population_scale.csv") if r["arm"] == "register"),
                 key=lambda r: int(r["n"]))

    fig, (a, b, c) = row_figure(2.30, [1.22, 1.05, 1.02])

    # Panel a: 1-thread locked comparison against the R packages, under the
    # corrected time contract (full-size warm-up, then an identical timed call).
    arms = [
        ("ltfgrs_pa", "LTFGRS PA", GREY, 4.2),
        ("ltpred_pa", "LTpred PA", BLUE, 3.2),
        ("ltfhplus", "LTFHPlus Gibbs", GREY, 1.8),
        ("ltfgrs_gibbs", "LTFGRS Gibbs", GREY, 0.9),
        ("ltpred_gibbs", "LTpred Gibbs", BLUE, 0.0),
    ]
    category_axis(a, [y for _, _, _, y in arms], [label for _, label, _, _ in arms])
    means = {}
    for key, _, color, y in arms:
        ms = np.array([float(r[f"ms_per_fam_{key}"]) for r in one])
        means[key] = ms.mean()
        # Draw the capped range on its own line. On the shared log scale
        # the full span can be narrower than the mean marker.
        a.hlines(y - 0.20, ms.min(), ms.max(), color=color, lw=0.7, zorder=4)
        a.vlines([ms.min(), ms.max()], y - 0.25, y - 0.15, color=color, lw=0.45, zorder=4)
        a.plot(ms.mean(), y, "o", ms=3.6, color=color, mec="white", mew=0.4, zorder=3)
        a.annotate(np.format_float_positional(ms.mean(), precision=3, unique=False,
                                              fractional=False, trim="k"),
                   (ms.max(), y), xytext=(4, 0), textcoords="offset points", va="center",
                   fontsize=6.9, color=TEXT)

    def ratios(table, numerator, denominator):
        return np.array([float(r[f"seconds_{numerator}"]) / float(r[f"seconds_{denominator}"])
                         for r in table])

    def mean_col(table, key):
        return np.mean([float(r[key]) for r in table])

    pa_ratios = ratios(one, "ltfgrs_pa", "ltpred_pa")
    gb_ratios = ratios(one, "ltfhplus", "ltpred_gibbs")
    gb_grs_ratios = ratios(one, "ltfgrs_gibbs", "ltpred_gibbs")
    fold_pa, fold_gb, fold_gb_grs = (r.mean() for r in (pa_ratios, gb_ratios, gb_grs_ratios))
    a.annotate("", xy=(means["ltpred_pa"], 3.7), xytext=(means["ltfgrs_pa"], 3.7),
               arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=0.85, mutation_scale=7))
    a.text(np.sqrt(means["ltpred_pa"] * means["ltfgrs_pa"]), 3.77, f"{int(round(fold_pa)):,}× faster",
           ha="center", va="bottom", fontsize=6.9, fontweight="bold", color=ORANGE)
    # Both R Gibbs rows against LTpred Gibbs: a spine from the LTpred row up to
    # each R row, so the label cannot be read as one R row against the other.
    a.vlines(means["ltpred_gibbs"], 0.0, 1.8, color=TEAL, lw=0.85, zorder=1)
    for key, y in (("ltfgrs_gibbs", 0.9), ("ltfhplus", 1.8)):
        a.hlines(y, means["ltpred_gibbs"], means[key], color=TEAL, lw=0.85, zorder=1)
    a.text(means["ltpred_gibbs"] / 1.5, 0.45,
           f"{min(fold_gb, fold_gb_grs):.2f}–{max(fold_gb, fold_gb_grs):.2f}× faster",
           ha="right", va="center", fontsize=6.9, fontweight="bold", color=TEAL)

    a.set_xscale("log")
    a.set(xlim=(0.0025, 240), ylim=(-0.55, 4.75), xlabel="Time per family (ms, log scale)")
    a.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a.xaxis.set_minor_locator(FixedLocator([]))
    panel(a, "a", f"Matched R runs ({one[0]['n_fam']} families, 1 thread)")

    num["foldpa"] = fmt_int(fold_pa)
    num["foldgibbs"] = f"{fold_gb:.2f}"
    num["foldgibbsltfgrs"] = f"{fold_gb_grs:.2f}"
    for name, r, digits in (("foldpa", pa_ratios, 0), ("foldgibbs", gb_ratios, 3),
                            ("foldgibbsltfgrs", gb_grs_ratios, 3)):
        num[f"{name}se"] = f"{r.std(ddof=1) / np.sqrt(r.size):.{digits}f}"
    num["lockpa"] = f"{mean_col(one, 'rmse_pa_ltfgrs'):.5f}"
    num["lockgibbs"] = f"{mean_col(one, 'rmse_gibbs_ltfhplus'):.4f}"
    num["lockgibbsltfgrs"] = f"{mean_col(one, 'rmse_gibbs_ltfgrs_gibbs'):.4f}"
    num["lockrssltfgrs"] = fmt_int(mean_col(one, "peak_rss_bytes_ltfgrs_pa") / 1048576.0)
    num["lockreps"] = fmt_int(len(one))
    num["lockfamilies"] = fmt_int(float(one[0]["n_fam"]))
    num["lockload"] = f"{float(one[0]['load_1min_start']):.2f}"
    num["lockmsltfgrspa"] = f"{means['ltfgrs_pa']:.2f}"
    num["lockmsltpredpa"] = f"{means['ltpred_pa']:.4f}"
    num["lockmsltfhplus"] = f"{means['ltfhplus']:.1f}"
    num["lockmsltfgrsgibbs"] = f"{means['ltfgrs_gibbs']:.1f}"
    num["lockmsltpredgibbs"] = f"{means['ltpred_gibbs']:.1f}"
    num["lockwarmltpredpa"] = fmt_int(1000.0 * mean_col(one, "seconds_ltpred_pa_warmup_full"))
    num["lockwarmltpredpams"] = f"{1000.0 * mean_col(one, 'seconds_ltpred_pa_warmup_full'):.1f}"
    warm_pa_ms = 1000.0 * mean_col(one, "seconds_ltpred_pa")
    old_contract_pa_ms = 1000.0 * mean_col(stale, "seconds_ltpred_pa")
    num["lockwarmcallms"] = f"{warm_pa_ms:.3f}"
    num["lockoldexcessms"] = f"{old_contract_pa_ms - warm_pa_ms:.1f}"

    # The archived lock (v0.4.1 tree, eight-family warm-up) and the same design
    # rerun on the current tree under that old contract: what the revision
    # corrected, kept as numbers for the report and the talk.
    num["foldpacommit"] = fmt_int(ratios(archived, "ltfgrs_pa", "ltpred_pa").mean())
    num["foldgibbscommit"] = f"{ratios(archived, 'ltfhplus', 'ltpred_gibbs').mean():.2f}"
    num["lockmsltfgrspacommit"] = f"{mean_col(archived, 'ms_per_fam_ltfgrs_pa'):.2f}"
    num["lockmsltpredpacommit"] = f"{mean_col(archived, 'ms_per_fam_ltpred_pa'):.4f}"
    num["lockrssltfgrscommit"] = fmt_int(mean_col(archived, "peak_rss_bytes_ltfgrs_pa") / 1048576.0)
    num["foldpaoldcontract"] = fmt_int(ratios(stale, "ltfgrs_pa", "ltpred_pa").mean())
    num["lockmsltpredpaoldcontract"] = f"{mean_col(stale, 'ms_per_fam_ltpred_pa'):.4f}"
    num["lockmsltpredpaoldcontracttotal"] = f"{old_contract_pa_ms:.1f}"

    # Panel b: Scaling with pedigree size (2,000 families, 4 threads)
    nrel = np.array([int(r["n_relatives"]) for r in scale])
    tg = np.array([float(r["t_gibbs"]) for r in scale])
    tpa = np.array([float(r["t_pa"]) for r in scale])
    tarr = np.array([float(r["t_pa_array"]) for r in scale])
    speedups = np.array([float(r["speedup"]) for r in scale])

    b.plot(nrel, tg, "s-", ms=3.0, lw=1.0, color=GREY)
    b.plot(nrel, tpa, "o-", ms=3.0, lw=1.0, color=BLUE)
    b.plot(nrel, tarr, "^-", ms=3.0, lw=1.0, color=TEAL)
    b.text(10.6, tg[-1], "Grouped\nGibbs", va="center", ha="left", fontsize=SMALL, color=GREY)
    b.text(10.6, tpa[-1], "PA,\nobject API", va="center", ha="left", fontsize=SMALL, color=BLUE, fontweight="bold")
    b.text(10.6, tarr[-1], "PA,\narray kernel", va="center", ha="left", fontsize=SMALL, color=TEAL)
    b.text(2.0, 0.35, f"PA object API is {int(round(speedups.min()))}–{int(round(speedups.max()))}×\nfaster than Gibbs",
           va="center", ha="left", fontsize=SMALL, color=BLUE)
    b.set_yscale("log")
    b.set(xlim=(1.5, 14.6), ylim=(2e-4, 30), xlabel="Relatives per family", ylabel="Time for 2,000 families (s)")
    b.set_xticks(nrel)
    b.yaxis.set_major_locator(FixedLocator([1e-3, 1e-2, 1e-1, 1, 10]))
    b.yaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    b.yaxis.set_minor_locator(FixedLocator([]))
    b.grid(axis="y", color=GRID, lw=0.55)
    panel(b, "b", "Pedigree size (v0.4.0, 4 threads)")

    num["scalespeedlo"] = fmt_int(speedups.min())
    num["scalespeedhi"] = fmt_int(speedups.max())
    arr_rates = [float(r["fam_per_s_pa_array"]) / 1e6 for r in rows("bench_scaling.csv") if r["axis"] == "n_fam"]
    num["arrlo"] = f"{min(arr_rates):.2f}"
    num["arrhi"] = f"{max(arr_rates):.2f}"

    # Panel c: End-to-end register scaling
    x = [int(r["n"]) / 1000 for r in pop]
    y = [float(r["seconds"]) for r in pop]
    gwas = demo["stages"]["gwas_scores"]
    c.plot(x, y, "o-", ms=3.4, lw=1.0, color=BLUE)
    c.plot(gwas["probands"] / 1000, gwas["seconds"], "D", ms=3.8, color=ORANGE, mec="white", mew=0.4, zorder=4)
    c.plot([x[-1], x[-1]], [y[-1] - 2.2, 13.6], color=BLUE, lw=0.5, solid_capstyle="butt")
    c.text(x[-1] + 6, 12.6, f"Two generations\n{y[-1]:.1f} s, {int(round(float(pop[-1]['peak_rss_mib'])))} MiB RSS",
           ha="right", va="top", fontsize=6.7, color=BLUE)
    c.annotate(f"Four generations, {gwas['seconds']:.1f} s\n{int(round(gwas['median_relatives']))} median relatives",
               xy=(gwas["probands"] / 1000, gwas["seconds"]), xytext=(7, -1),
               textcoords="offset points", ha="left", va="bottom", fontsize=6.7, color=ORANGE)
    c.set(xlim=(0, 218), ylim=(0, 36.5), xlabel="Probands (thousands)", ylabel="Wall time (s)")
    c.xaxis.set_major_locator(MultipleLocator(50))
    c.yaxis.set_major_locator(MultipleLocator(10))
    c.grid(axis="y", color=GRID, lw=0.55)
    panel(c, "c", "Register scaling")

    num["popn"] = fmt_int(int(pop[-1]["n"]))
    num["poppeople"] = fmt_int(int(pop[-1]["population"]))
    num["popsecs"] = f"{y[-1]:.1f}"
    num["poprss"] = fmt_int(float(pop[-1]["peak_rss_mib"]))
    num["poprate"] = fmt_int(float(pop[-1]["per_second"]))
    save(fig, "overview_speed.pdf")


def fig_agreement(num, demo):
    sc, eng = demo["scatter"], demo["engines"]
    acc = rows("bench_accuracy.csv")
    fig, (a, b) = row_figure(2.25, [1.10, 1.0])

    # Panel a: Residuals vs quadrature (Gibbs underneath, PA on top in high-contrast blue)
    quad = np.array(sc["quadrature"])
    pa_diff = 1e3 * (np.array(sc["pa"]) - quad)
    gb_diff = 1e3 * (np.array(sc["gibbs"]) - quad)
    a.axhline(0, color=GRID, lw=0.9, zorder=0)
    a.scatter(quad, gb_diff, s=6, alpha=0.45, color="#9AA7B0", linewidths=0, label="Gibbs", zorder=2)
    a.scatter(quad, pa_diff, s=7, alpha=0.72, color=BLUE, linewidths=0, label="PA", zorder=3)
    a.text(0.04, 0.82,
           f"RMSE (all {eng['families']:,} families)\nPA {eng['rmse_pa_quadrature']:.4f}, Gibbs {eng['rmse_gibbs_quadrature']:.4f}",
           transform=a.transAxes, ha="left", va="top", fontsize=6.8)
    a.set(xlabel="Quadrature reference score", ylabel=r"Engine minus quadrature ($\times 10^{-3}$)",
          ylim=(-11, 26))
    a.legend(loc="upper left", markerscale=1.7, ncol=2, handletextpad=0.2, columnspacing=0.8)
    panel(a, "a", "Difference from quadrature")

    # Panel b: PA–Gibbs agreement across prevalence and heritability settings.
    structs = [("parents", "Parents"), ("parents+sibs", "Parents + 2 sibs"), ("extended", "Extended")]
    prev_styles = [
        ("0.01", "K = 0.01", ORANGE, "^"),
        ("0.05", "K = 0.05", BLUE, "s"),
        ("0.2", "K = 0.20", TEAL, "o"),
    ]
    y_pos = np.arange(len(structs))[::-1]
    category_axis(b, y_pos, [label for _, label in structs])
    for yy, (skey, _) in zip(y_pos, structs):
        for pkey, plabel, color, marker in prev_styles:
            sub = sorted((row for row in acc if row["structure"] == skey and row["prevalence"] == pkey),
                         key=lambda row: float(row["h2"]))
            vals = 1e4 * (1.0 - np.array([float(row["gibbs_pa_corr"]) for row in sub]))
            se = 1e4 * np.array([float(row["se_gibbs_pa_corr"]) for row in sub])
            offsets = np.linspace(-0.22, 0.22, len(vals))
            b.errorbar(vals, yy + offsets, xerr=se, fmt=marker, ms=2.9, color=color, lw=0.75,
                       capsize=1.5, label=plabel if yy == y_pos[0] else None, zorder=3)
    b.set(xlim=(-0.05, 5.4), ylim=(-0.52, 2.92),
          xlabel=r"1 $-$ correlation of PA with Gibbs ($\times 10^{-4}$)")
    b.legend(loc="upper center", ncol=3, handletextpad=0.12, columnspacing=0.85,
             fontsize=6.9, bbox_to_anchor=(0.5, 1.02))
    panel(b, "b", "PA and Gibbs across 27 designs")

    num["accmin"] = f"{min(float(r['gibbs_pa_corr']) for r in acc):.5f}"
    num["enginefam"] = fmt_int(eng["families"])
    num["engineparmse"] = f"{eng['rmse_pa_quadrature']:.4f}"
    num["enginegbrmse"] = f"{eng['rmse_gibbs_quadrature']:.4f}"
    num["enginepasamplemax"] = f"{np.max(np.abs(np.array(sc['pa']) - quad)):.3f}"
    save(fig, "overview_agreement.pdf")


def paired_interval(num, name, mean, half_width, digits=3):
    num[name] = f"{float(mean):.{digits}f}"
    num[f"{name}low"] = f"{float(mean) - float(half_width):.{digits}f}"
    num[f"{name}high"] = f"{float(mean) + float(half_width):.{digits}f}"


def fig_power(num):
    pers = [r for r in rows("bench_ltfhpp_personalization.csv")
            if r["scenario"] == "integrated_age_sex_cohort"]
    conf = sorted(rows("bench_confounding.csv"), key=lambda r: float(r["trend_R"]))
    pgs = rows("bench_pgs_comparison.csv")

    fig, (a, b, c) = row_figure(2.35, [1.18, 1.05, 1.02])

    # Panel a: Stepwise GWAS ablation
    arms_a = [
        ("case/control", "Case/control", GREY),
        ("ADuLT (no family history)", "ADuLT (proband only)", MUTED_BLUE),
        ("LT-FH (single K)", "LT-FH (one threshold)", BLUE),
        ("FH + age CIP", "LT-FH + age", TEAL),
        ("LT-FH++ (full CIP)", "LT-FH++ (age, sex, cohort)", ORANGE),
    ]
    pos_a = np.arange(len(arms_a))[::-1]
    category_axis(a, pos_a, [lbl for _, lbl, _ in arms_a])
    a.axvline(1.0, color=GREY, ls="--", lw=0.7, zorder=0)
    for (key, _, color), y in zip(arms_a, pos_a):
        v = np.array([float(r["effN_vs_cc_adjusted"]) for r in pers
                      if r["row_type"] == "replicate" and r["phenotype"] == key])
        hw = t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size) if v.std(ddof=1) > 0 else 0.0
        a.errorbar(v.mean(), y, xerr=hw, fmt="o", ms=3.6, lw=1.0, capsize=2, color=color, zorder=3)
        a.annotate(f"{v.mean():.3f}", (v.mean() + hw, y), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=6.8,
                   fontweight="bold" if color == ORANGE else "normal", color=TEXT)
    a.set(xlim=(0.975, 1.275), ylim=(-0.55, 4.55), xlabel="Causal-SNP signal relative to case/control")
    a.xaxis.set_major_locator(FixedLocator([1.0, 1.1, 1.2]))
    panel(a, "a", "Association signal")

    # Panel b: Cohort confounding lambda_GC
    r_vals = np.array([float(r["trend_R"]) for r in conf])
    series = [
        ("single_K", "Single-K FH", ORANGE, "s"),
        ("casecontrol", "Case/control", GREY, "^"),
        ("cohort", "Cohort CIP FH", BLUE, "o"),
    ]
    b.axhline(1.0, color=GREY, ls="--", lw=0.75, zorder=0)
    ends = {}
    for key, label, color, marker in series:
        y = np.array([float(r[f"lgc_strat_{key}"]) for r in conf])
        se = np.array([float(r[f"se_lgc_strat_{key}"]) for r in conf])
        ends[key] = y[-1]
        b.errorbar(r_vals, y, yerr=se, fmt=f"{marker}-", ms=3.4, lw=1.0, capsize=2, color=color, zorder=3)
    # Place direct labels in clean empty wedges (zero line crossings)
    b.text(1.05, 15.6, f"One threshold for\nall cohorts ({ends['single_K']:.2f})", ha="left", va="center",
           fontsize=6.6, fontweight="bold", color=ORANGE)
    b.text(4.32, 9.5, f"Case/control\n({ends['casecontrol']:.2f})", ha="right", va="center",
           fontsize=6.4, color=GREY)
    b.text(4.30, 2.7, f"Cohort-specific\nthresholds ({ends['cohort']:.2f})", ha="right", va="center",
           fontsize=6.5, fontweight="bold", color=BLUE)
    b.set(xlim=(0.8, 4.38), ylim=(0, 18.8), xlabel="Rise in prevalence over 30 birth years",
          ylabel=r"Stratified-null $\lambda_{\mathrm{GC}}$")
    b.set_xticks([1, 2, 3, 4])
    b.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x)}×"))
    b.yaxis.set_major_locator(MultipleLocator(5))
    b.grid(axis="y", color=GRID, lw=0.55)
    panel(b, "b", "Null inflation under a cohort trend")

    # Panel c: PGS complementarity
    arms_c = [
        ("case/control", "Case/control", GREY),
        ("LT-FH (PA)", "LT-FH", MUTED_BLUE),
        ("PGS", "PGS", BLUE),
        ("PGS + LT-FH joint", "PGS + LT-FH", ORANGE),
    ]
    pos_c = np.arange(len(arms_c))[::-1]
    category_axis(c, pos_c, [lbl for _, lbl, _ in arms_c])
    c_means = {}
    for (key, _, color), y in zip(arms_c, pos_c):
        v = np.array([float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == key])
        hw = t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
        c_means[key] = v.mean()
        c.errorbar(v.mean(), y, xerr=hw, fmt="o", ms=3.6, lw=1.0, capsize=2, color=color, zorder=3)
        c.annotate(f"{v.mean():.3f}", (v.mean() + hw, y), xytext=(4, 0),
                   textcoords="offset points", va="center", fontsize=6.8,
                   fontweight="bold" if color == ORANGE else "normal", color=TEXT)
    c.annotate("", xy=(c_means["PGS + LT-FH joint"], 0.5), xytext=(c_means["PGS"], 0.5),
               arrowprops=dict(arrowstyle="<->", color=ORANGE, lw=0.85, mutation_scale=7))
    pgs_added = next(r for r in pgs if r["comparison"] == "PGS + LT-FH joint - PGS" and r["metric"] == "r2_g")
    c.text(0.5 * (c_means["PGS"] + c_means["PGS + LT-FH joint"]), 0.56, f"{float(pgs_added['delta_mean']):+.3f}",
           ha="center", va="bottom", fontsize=6.8, fontweight="bold", color=ORANGE)
    c.set(xlim=(0.06, 0.445), ylim=(-0.55, 3.55), xlabel=r"Held-out $R^2$ with true genetic liability")
    c.xaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3, 0.4]))
    panel(c, "c", "Combination with a PGS")

    adult = "ADuLT (no family history)"
    single_k = "LT-FH (single K)"
    age_cip = "FH + age CIP"
    full = "LT-FH++ (full CIP)"
    for arm, name in [(adult, "ncpadult"), (single_k, "ncpsinglek"), (age_cip, "ncpage"), (full, "ncpfull")]:
        value = [float(r["effN_vs_cc_adjusted"]) for r in pers
                 if r["row_type"] == "replicate" and r["phenotype"] == arm]
        num[name] = f"{np.mean(value):.3f}"
    added = next(r for r in pers if r["contrast_left"] == adult and r["contrast_right"] == full)
    paired_interval(num, "ncpadded", added["delta_effN_vs_cc_adjusted"], added["delta_effN_vs_cc_adjusted_ci95"])
    age_vs_sk = next(r for r in pers if r["contrast_left"] == single_k and r["contrast_right"] == full)
    paired_interval(num, "ncpfullvssk", age_vs_sk["delta_effN_vs_cc_adjusted"], age_vs_sk["delta_effN_vs_cc_adjusted_ci95"])

    pgs_only = [float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS"]
    ltfh_only = [float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "LT-FH (PA)"]
    joint = [float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS + LT-FH joint"]
    corr_obs = [float(r["corr_pgs_fh"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS + LT-FH joint"]
    corr_th = [float(r["theory_corr_pgs_fh"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS + LT-FH joint"]
    num["rspgs"] = f"{np.mean(pgs_only):.3f}"
    num["rsltfh"] = f"{np.mean(ltfh_only):.3f}"
    num["rsjoint"] = f"{np.mean(joint):.3f}"
    num["pgsfhcorr"] = f"{np.mean(corr_obs):.3f}"
    num["pgsfhtheory"] = f"{np.mean(corr_th):.3f}"
    paired_interval(num, "rsadded", pgs_added["delta_mean"], pgs_added["delta_ci95"])

    trend = conf[-1]
    for key, name in [("single_K", "lgcsingle"), ("cohort", "lgccohort"), ("casecontrol", "lgccc")]:
        num[name] = f"{float(trend[f'lgc_strat_{key}']):.2f}"
        num[f"{name}se"] = f"{float(trend[f'se_lgc_strat_{key}']):.2f}"
    save(fig, "overview_power.pdf")


def fig_calibration(num):
    cal = [r for r in rows("bench_calibration.csv") if r["panel"] == "misspec"]
    mix = [r for r in rows("bench_pafgrs_mixture.csv")
           if r["row_type"] == "replicate" and r["regime"] == "mid"]

    fig = plt.figure(figsize=(WIDTH, 2.60))
    outer = GridSpec(1, 2, figure=fig, width_ratios=[1.05, 1.25],
                     wspace=0.34, left=0.075, right=0.985, top=0.91, bottom=0.175)

    # Panel a: stacked subpanels (NO dual axes) for assumed h2 sensitivity
    left = GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0], height_ratios=[1.45, 1.0], hspace=0.15)
    a1 = fig.add_subplot(left[0])
    a2 = fig.add_subplot(left[1], sharex=a1)

    h2_vals = np.array([float(r["assumed_h2"]) for r in cal])
    slope = np.array([float(r["slope_pa"]) for r in cal])
    slope_se = np.array([float(r["se_slope_pa"]) for r in cal])
    corr = np.array([float(r["corr_pa"]) for r in cal])
    corr_se = np.array([float(r["se_corr_pa"]) for r in cal])
    t_crit = t.ppf(0.975, 4)

    a1.axvline(0.5, color=GREY, ls=":", lw=0.75, zorder=0)
    a1.axhline(1.0, color=GREY, ls="--", lw=0.75, zorder=0)
    a1.errorbar(h2_vals, slope, yerr=t_crit * slope_se, fmt="o-", ms=3.4, lw=1.0,
                capsize=2, color=ORANGE, zorder=3)
    a1.annotate(f"{slope[0]:.2f}", (h2_vals[0], slope[0]), xytext=(5, -2),
                textcoords="offset points", fontsize=6.8, color=ORANGE)
    a1.annotate(f"{slope[3]:.3f} (true $h^2$)", (0.5, slope[3]), xytext=(6, 6),
                textcoords="offset points", fontsize=6.7, color=BLUE, fontweight="bold")
    a1.annotate(f"{slope[-1]:.2f}", (h2_vals[-1], slope[-1]), xytext=(-3, 6),
                textcoords="offset points", ha="right", fontsize=6.8, color=ORANGE)
    a1.set(ylim=(0.45, 2.55), ylabel="Calibration slope")
    a1.yaxis.set_major_locator(FixedLocator([0.5, 1.0, 1.5, 2.0, 2.5]))
    a1.tick_params(axis="x", labelbottom=False)
    a1.grid(axis="y", color=GRID, lw=0.55)
    panel(a1, "a", r"Assumed $h^2$ (true value 0.5)")

    a2.axvline(0.5, color=GREY, ls=":", lw=0.75, zorder=0)
    a2.errorbar(h2_vals, corr, yerr=t_crit * corr_se, fmt="s-", ms=3.0, lw=1.0,
                capsize=2, color=BLUE, zorder=3)
    a2.text(0.5, 0.368, f"{corr.min():.3f}–{corr.max():.3f}",
            ha="center", va="bottom", fontsize=6.7, color=BLUE, fontweight="bold")
    a2.set(xlim=(0.15, 0.85), ylim=(0.35, 0.50), xlabel=r"Assumed liability-scale $h^2$", ylabel="Correlation\nwith truth")
    a2.set_xticks([0.2, 0.4, 0.5, 0.6, 0.8])
    a2.yaxis.set_major_locator(FixedLocator([0.35, 0.43, 0.50]))
    a2.grid(axis="y", color=GRID, lw=0.55)

    # Panel b: Case encoding & onset mechanism (heavy mid-life censoring)
    ax_b = fig.add_subplot(outer[1])
    models = [
        ("crossing", "Threshold\ncrossing"),
        ("dependent", "Coupled onset\n($\\rho = 0.6$)"),
        ("stochastic", "Stochastic\nonset"),
    ]
    encodings = [
        ("pinned + no-mixture", "Case pinned at onset", BLUE, "o", 0.20),
        ("base + no-mixture", "Lifetime interval", GREY, "s", 0.02),
        ("base + mixture", "Lifetime interval, mixture", TEAL, "D", -0.16),
        ("interval + mixture", "Age interval, mixture", ORANGE, "^", -0.32),
    ]
    y_m = np.arange(len(models))[::-1]
    category_axis(ax_b, y_m, [lbl for _, lbl in models])
    ax_b.axvline(1.0, color=GREY, ls="--", lw=0.85, zorder=0)
    seen = set()
    for yy, (mkey, _) in zip(y_m, models):
        for akey, alabel, color, marker, dy in encodings:
            vals = np.array([float(r["slope_pa"]) for r in mix
                             if r["onset_model"] == mkey and r["arm"] == akey])
            if vals.size == 0:
                continue
            hw = t.ppf(0.975, vals.size - 1) * vals.std(ddof=1) / np.sqrt(vals.size)
            lbl = alabel if alabel not in seen else None
            seen.add(alabel)
            ax_b.errorbar(vals.mean(), yy + dy, xerr=hw, fmt=marker, ms=3.5, lw=1.0,
                          capsize=1.8, color=color, label=lbl, zorder=3)
            if (mkey == "crossing" and akey in ("pinned + no-mixture", "base + no-mixture", "interval + mixture")) or \
               (mkey == "dependent" and akey == "pinned + no-mixture") or \
               (mkey == "stochastic" and akey == "base + mixture"):
                dx = -5 if vals.mean() < 0.96 else 5
                ha = "right" if dx < 0 else "left"
                digits = 3 if akey in ("pinned + no-mixture", "base + mixture") and mkey != "dependent" else 2
                ax_b.annotate(f"{vals.mean():.{digits}f}", (vals.mean() + (hw if dx > 0 else -hw), yy + dy),
                              xytext=(dx, 0), textcoords="offset points", va="center", ha=ha,
                              fontsize=6.7, color=color, fontweight="bold")
    ax_b.set(xlim=(0.74, 1.31), ylim=(-0.52, 2.52), xlabel="Calibration slope under heavy mid-life censoring")
    ax_b.xaxis.set_major_locator(FixedLocator([0.8, 0.9, 1.0, 1.1, 1.2]))
    ax_b.legend(loc="lower right", bbox_to_anchor=(1.0, 0.0), handletextpad=0.22,
                labelspacing=0.3, borderaxespad=0.2, title="Case and control encoding",
                title_fontsize=SMALL, alignment="left")
    panel(ax_b, "b", "Case encoding under three onset models")

    num["calslopelo"] = f"{slope[-1]:.2f}"
    num["calslopehi"] = f"{slope[0]:.2f}"
    num["calslopetrue"] = f"{slope[3]:.3f}"
    num["calcorrlo"] = f"{corr.min():.3f}"
    num["calcorrhi"] = f"{corr.max():.3f}"

    def _mean_mix(model, arm):
        v = [float(r["slope_pa"]) for r in mix if r["onset_model"] == model and r["arm"] == arm]
        return float(np.mean(v))

    num["mixcrosspin"] = f"{_mean_mix('crossing', 'pinned + no-mixture'):.3f}"
    num["mixcrossbase"] = f"{_mean_mix('crossing', 'base + no-mixture'):.2f}"
    num["mixcrossint"] = f"{_mean_mix('crossing', 'interval + mixture'):.2f}"
    coupled = {(r["arm"], r["rep"]): float(r["slope_pa"])
               for r in mix if r["onset_model"] == "dependent"}
    pinned_errors = {rep: abs(slope - 1.0) for (arm, rep), slope in coupled.items()
                     if arm == "pinned + no-mixture"}
    num["mixdeppin"] = f"{_mean_mix('dependent', 'pinned + no-mixture'):.3f}"
    for name, arm in (("mixdepbase", "base + no-mixture"), ("mixdepmix", "base + mixture")):
        num[name] = f"{_mean_mix('dependent', arm):.3f}"
        differences = np.array([abs(coupled[arm, rep] - 1.0) - err
                                for rep, err in pinned_errors.items()])
        hw = t.ppf(0.975, differences.size - 1) * differences.std(ddof=1) / np.sqrt(differences.size)
        paired_interval(num, f"{name}delta", differences.mean(), hw)
    num["mixstochmix"] = f"{_mean_mix('stochastic', 'base + mixture'):.3f}"
    save(fig, "overview_calibration.pdf")


def fig_fitting(num):
    pw = rows("bench_pairwise_recovery.csv")
    asc = [r for r in rows("bench_ascertainment.csv") if r["arm"] == "ipw"]

    fig, (a, b) = row_figure(2.35, [1.05, 1.15])

    # Panel a: Pairwise composite-likelihood recovery across cohort sizes.
    comps = [
        ("A", "A (0.30)", BLUE, "o", 0.30),
        ("C", "C (0.15)", TEAL, "s", 0.15),
        ("M", "M (0.10)", ORANGE, "^", 0.10),
    ]
    n_grid = sorted({int(r["n_fam"]) for r in pw})
    for comp, label, color, marker, truth in comps:
        sub = sorted((r for r in pw if r["comp"] == comp), key=lambda r: int(r["n_fam"]))
        xs = np.array([int(r["n_fam"]) for r in sub])
        means = np.array([float(r["truth"]) + float(r["bias"]) for r in sub])
        sds = np.array([float(r["sd"]) for r in sub])
        a.axhline(truth, xmax=0.82, color=color, ls=":", lw=0.75, alpha=0.6, zorder=0)
        a.errorbar(xs, means, yerr=sds, fmt=f"{marker}-", ms=3.1, lw=1.0, capsize=2, color=color, zorder=3)
        a.annotate(label, (xs[-1], truth), xytext=(5, 0), textcoords="offset points",
                   va="center", ha="left", fontsize=6.9, fontweight="bold", color=color)
    a.set_xscale("log")
    a.set(xlim=(1100, 48000), ylim=(0.01, 0.39), xlabel="Independent families $N$ (log scale)",
          ylabel="Fitted variance component")
    a.xaxis.set_major_locator(FixedLocator(n_grid))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{int(x // 1000)}k" if x >= 3000 else "1.5k"))
    a.xaxis.set_minor_locator(FixedLocator([]))
    a.yaxis.set_major_locator(FixedLocator([0.1, 0.2, 0.3]))
    a.grid(axis="y", color=GRID, lw=0.55)
    covs = [100.0 * float(r["coverage"]) for r in pw]
    ratios = [float(r["se_over_sd"]) for r in pw]
    num["pwcohorts"] = fmt_int(sum(int(r["reps"]) for r in pw if r["comp"] == "A"))
    panel(a, "a", "Recovery of variance components")
    num["pwcovlo"] = f"{min(covs):.1f}"
    num["pwcovhi"] = f"{max(covs):.1f}"
    num["pwsesdlo"] = f"{min(ratios):.2f}"
    num["pwsesdhi"] = f"{max(ratios):.2f}"

    # Panel b: Weighted and unweighted fits under each sampling design.
    schemes = [
        ("population", "Population"),
        ("random_50", "Random half of population"),
        ("enriched_20", "20% cases"),
        ("case_control", "50% cases"),
        ("proband_case", "Affected probands only"),
    ]
    by_scheme = {r["scheme"]: r for r in asc}
    y_s = np.arange(len(schemes))[::-1]
    category_axis(b, y_s, [lbl for _, lbl in schemes])
    truth = float(by_scheme["population"]["truth"])
    b.axvline(truth, color=GREY, ls="--", lw=0.8, zorder=0)
    b.axvline(0.9999, color=ORANGE, ls=":", lw=0.8, alpha=0.65, zorder=0)
    b.text(truth * 0.985, 4.44, f"Truth {truth:.2f}", ha="right", va="bottom", fontsize=6.6, color=GREY)
    b.text(0.985, 4.44, "Upper bound", ha="right", va="bottom", fontsize=6.6, color=ORANGE)

    for yy, (skey, _) in zip(y_s, schemes):
        r = by_scheme[skey]
        if r["target"] == "ipw_undefined":
            uw = float(r["fitted_mean"])
            b.errorbar(uw, yy, xerr=float(r["sd"]), fmt="s", ms=3.4, color=ORANGE, lw=0.85, capsize=1.8)
            b.text(0.95, yy, "Weights undefined", ha="right", va="center", fontsize=6.7, color=BLUE)
        else:
            uw = float(r["unweighted_mean"])
            ipw = float(r["fitted_mean"])
            ipw_sd = float(r["sd"])
            b.errorbar(uw, yy + 0.12, xerr=float(r["unweighted_sd"]), fmt="s", ms=3.4,
                       color=ORANGE, lw=0.85, capsize=1.8)
            b.errorbar(ipw, yy - 0.12, xerr=ipw_sd, fmt="o", ms=3.4,
                       color=BLUE, lw=0.85, capsize=1.8)
    b.set(xlim=(0.23, 1.06), ylim=(-0.52, 4.82), xlabel=r"Fitted $h^2$")
    b.xaxis.set_major_locator(FixedLocator([0.25, 0.5, 0.75, 1.0]))
    b.text(0.61, 4.13, "Unweighted", va="center", fontsize=SMALL, color=ORANGE)
    b.text(0.61, 3.87, "Inverse-probability weighted", va="center", fontsize=SMALL, color=BLUE)
    panel(b, "b", "Family sampling and weighting")

    num["ipwcc"] = f"{float(by_scheme['case_control']['fitted_mean']):.3f}"
    num["ipwen"] = f"{float(by_scheme['enriched_20']['fitted_mean']):.3f}"
    num["ipwpop"] = f"{float(by_scheme['population']['fitted_mean']):.3f}"
    num["ipwn"] = fmt_int(int(by_scheme["case_control"]["n_fam"]))
    save(fig, "overview_fitting.pdf")


def extra_numbers(num):
    """Export additional verified summary numbers from retained CSVs."""
    data = json.loads((EVID / "fixed_cohort.json").read_text())
    rare, = [c for c in data["cohorts"] if c["prev"] == .01]
    estimates = np.asarray(rare["estimate"])
    num["hemean"] = f"{estimates.mean():.3f}"
    num["hesd"] = f"{estimates.std(ddof=1):.4f}"
    num["herms"] = f"{np.sqrt(np.mean(np.square(rare['reported_se']))):.4f}"
    num["hepw"] = f"{rare['pairwise_A']:.3f}"
    num["hepwse"] = f"{rare['pairwise_se']:.3f}"

    probes = json.loads((EVID / "review_timings.json").read_text())["measurements"]
    for key, name in (("pa_shared", "pinreuse"), ("register_6", "deepreg")):
        run = probes[key]
        ratios = np.divide(run["base"], run["revised"])
        num[name] = f"{np.median(ratios):.2f}"
        num[name + "lo"], num[name + "hi"] = (f"{v:.2f}" for v in np.percentile(ratios, [25, 75]))

    reg = rows("bench_register_pipeline.csv")

    def _reg_vals(metric):
        return np.array([float(r["value"]) for r in reg if r["metric"] == metric and int(r["rep"]) > 0])

    d3 = _reg_vals("part1_corr_degree3")
    d1 = _reg_vals("part1_corr_degree1")
    dd = _reg_vals("part1_delta_corr_degree3_minus_degree1")
    hw_dd = t.ppf(0.975, dd.size - 1) * dd.std(ddof=1) / np.sqrt(dd.size)
    num["regdthree"] = f"{d3.mean():.3f}"
    num["regdone"] = f"{d1.mean():.3f}"
    paired_interval(num, "regddelta", dd.mean(), hw_dd)

    auc_h = _reg_vals("part3_auc_honest")
    auc_l = _reg_vals("part3_auc_leak_full")
    num["regauchonest"] = f"{auc_h.mean():.3f}"
    num["regaucleak"] = f"{auc_l.mean():.3f}"

    cip_rows = {(r["part"], r["metric"]): float(r["value"]) for r in rows("bench_cip_estimation.csv")}
    num["cipajerr"] = f"{100.0 * cip_rows[('aj_mortality', 'max_abs_err_crude')]:.2f}"
    num["cipkmbias"] = f"{100.0 * cip_rows[('km_mortality', 'max_abs_err_crude')]:.2f}"

    pc = rows("bench_personalised_compare.csv")
    mix_rmse = [float(r["rmse"]) for r in pc if r["estimator"] == "lock_pa_mixture_ltfgrs"]
    num["lockpamix"] = f"{np.mean(mix_rmse):.5f}"


def main():
    num = {}
    demo = json.loads((EVID / "overview_demo.json").read_text())
    install = json.loads((EVID / "overview_install.json").read_text())
    fig_concept(num)
    fig_demo(num, demo)
    fig_speed(num, demo)
    fig_agreement(num, demo)
    fig_power(num)
    fig_calibration(num)
    fig_fitting(num)
    extra_numbers(num)
    num.update({
        "instcore": f"{install['core']['seconds']:.1f}",
        "instfast": f"{install['fast']['seconds']:.1f}",
        "instsize": f"{install['core']['ltpred_mib']:.2f}",
        "instpython": install["python"],
        "instcommit": install["git_commit"],
    })
    TAB.mkdir(exist_ok=True)
    lines = ["% Generated by report/overview_figures.py."]
    lines += [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in sorted(num.items())]
    (TAB / "overview_numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
