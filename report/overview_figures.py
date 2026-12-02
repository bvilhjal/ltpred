"""Build the overview's figures and LaTeX numbers from retained evidence.

Run from the checkout with NumPy, SciPy and Matplotlib installed. On the
same plotting stack, unchanged inputs produce byte-identical figures.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import t  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmarks"
EVID = HERE / "evidence"
FIG = HERE / "figures"
TAB = HERE / "tables"

BLUE = "#1B4F72"
ORANGE = "#A64927"
GREY = "#687984"
MUTED_BLUE = "#8EADBF"
GRID = "#DCE5EB"
TEXT = "#222D35"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
    "font.size": 8.5, "axes.titlesize": 9, "axes.titleweight": "bold",
    "axes.labelsize": 8.5, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5, "text.color": TEXT, "axes.labelcolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": GREY, "axes.linewidth": 0.6,
    "xtick.color": TEXT, "ytick.color": TEXT,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.unicode_minus": False,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def rows(name):
    with (BENCH / name).open(newline="") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)


def fmt_int(value):
    return f"{int(round(value)):,}".replace(",", "{,}")


def category_axis(ax, positions, labels):
    ax.set_yticks(positions, labels)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    for pos in positions:
        ax.axhline(pos, color=GRID, lw=0.6, zorder=0)


def fig_speed(num, demo):
    one = rows("bench_ltfhplus_compare_1thread.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.55, 2.1), layout="constrained")
    arms = [
        ("ltfgrs_pa", "LTFGRS PA", GREY, 3.4),
        ("ltpred_pa", "LTpred PA", BLUE, 2.4),
        ("ltfhplus", "LTFHPlus Gibbs", GREY, 1),
        ("ltpred_gibbs", "LTpred Gibbs", BLUE, 0),
    ]
    category_axis(a, [y for _, _, _, y in arms], [label for _, label, _, _ in arms])
    for key, _, color, y in arms:
        ms = np.array([float(r[f"ms_per_fam_{key}"]) for r in one])
        a.hlines(y, ms.min(), ms.max(), color=color, lw=1.2)
        a.plot(ms.mean(), y, "o", ms=4.5, color=color, mec="white", mew=0.4)
        a.annotate(f"{ms.mean():.3g}", (ms.max(), y), xytext=(5, 0),
                   textcoords="offset points", va="center", fontsize=7.5)
    a.set_xscale("log")
    a.set(xlim=(0.003, 150), ylim=(-0.5, 3.9), xlabel="Milliseconds per family (log scale)")
    a.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    a.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    a.xaxis.set_minor_locator(FixedLocator([]))
    a.set_title("a   Same bounds, one thread", loc="left")

    for name in ("pa", "gibbs"):
        r_key = "ltfgrs_pa" if name == "pa" else "ltfhplus"
        fold = np.array([float(r[f"seconds_{r_key}"]) / float(r[f"seconds_ltpred_{name}"])
                         for r in one])
        num[f"fold{name}"] = fmt_int(fold.mean()) if name == "pa" else f"{fold.mean():.2f}"
    num["lockpa"] = f"{np.mean([float(r['rmse_pa_ltfgrs']) for r in one]):.5f}"
    num["lockgibbs"] = f"{np.mean([float(r['rmse_gibbs_ltfhplus']) for r in one]):.4f}"
    num["lockreps"] = fmt_int(len(one))
    num["lockfamilies"] = fmt_int(float(one[0]["n_fam"]))

    pop = sorted((r for r in rows("bench_population_scale.csv") if r["arm"] == "register"),
                 key=lambda r: int(r["n"]))
    x = [int(r["n"]) / 1000 for r in pop]
    y = [float(r["seconds"]) for r in pop]
    gwas = demo["stages"]["gwas_scores"]
    b.plot(x, y, "o-", ms=4.5, lw=1.1, color=BLUE, label="Two generations")
    b.plot(gwas["probands"] / 1000, gwas["seconds"], "D", ms=4.5, color=ORANGE,
           label="Three generations")
    b.set(xlim=(0, 215), ylim=(0, None), xlabel="Probands scored (thousands)", ylabel="Wall time (s)")
    b.xaxis.set_major_locator(MultipleLocator(50))
    b.grid(axis="y", color=GRID, linewidth=0.6)
    b.legend(loc="lower right")
    b.set_title("b   Scoring from register records", loc="left")
    num["popn"] = fmt_int(int(pop[-1]["n"]))
    num["poppeople"] = fmt_int(int(pop[-1]["population"]))
    num["popsecs"] = f"{y[-1]:.1f}"
    num["poprss"] = fmt_int(float(pop[-1]["peak_rss_mib"]))
    save(fig, "overview_speed.pdf")


def fig_agreement(num, demo):
    sc, eng = demo["scatter"], demo["engines"]
    acc = rows("bench_accuracy.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.55, 1.9), layout="constrained")
    quad = np.array(sc["quadrature"])
    for key, label, color in [("gibbs", "Gibbs", GREY), ("pa", "PA", BLUE)]:
        a.scatter(quad, 1e3 * (np.array(sc[key]) - quad), s=5, alpha=0.35,
                  color=color, linewidths=0, label=label)
    a.axhline(0, color=GRID, lw=0.8, zorder=0)
    a.set(xlabel="Quadrature score", ylabel=r"Score difference ($\times 10^{-3}$)")
    a.legend(loc="upper left", markerscale=2.1, ncol=2, handletextpad=0.15, columnspacing=0.7)
    a.set_title("a   Error relative to quadrature", loc="left")

    structs = [("parents", "Parents"), ("parents+sibs", "Parents + 2 siblings"),
               ("extended", "Extended")]
    y = np.arange(len(structs))[::-1]
    category_axis(b, y, [label for _, label in structs])
    for yy, (key, _) in zip(y, structs):
        r = np.array([float(row["gibbs_pa_corr"]) for row in acc if row["structure"] == key])
        jitter = np.linspace(-0.15, 0.15, len(r))
        b.scatter(1e4 * (1 - r), yy + jitter, s=12, color=BLUE, alpha=0.7, linewidths=0)
    b.set(xlim=(0, 5.2), ylim=(-0.55, 2.55), xlabel=r"Distance from perfect correlation ($10^{-4}$)")
    b.set_title("b   PA vs. Gibbs across 27 settings", loc="left")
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
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.55, 2.15), layout="constrained")
    pers = [r for r in rows("bench_ltfhpp_personalization.csv")
            if r["scenario"] == "integrated_age_sex_cohort"]
    pgs = rows("bench_pgs_comparison.csv")
    panels = [
        (a, pers, "phenotype", "effN_vs_cc_adjusted", [
            ("case/control", "Case/control"), ("ADuLT (no family history)", "ADuLT"),
            ("LT-FH (single K)", "LT-FH"), ("LT-FH++ (full CIP)", "LT-FH++")]),
        (b, pgs, "arm", "r2_g", [
            ("case/control", "Case/control"), ("LT-FH (PA)", "LT-FH"),
            ("PGS", "PGS"), ("PGS + LT-FH joint", "PGS + LT-FH")]),
    ]
    for ax, data, column, metric, arms in panels:
        positions = np.arange(len(arms))[::-1]
        category_axis(ax, positions, [label for _, label in arms])
        for (key, _), y, color in zip(arms, positions, [GREY, MUTED_BLUE, BLUE, ORANGE]):
            v = np.array([float(r[metric]) for r in data if r["row_type"] == "replicate" and r[column] == key])
            hw = t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size)
            ax.errorbar(v.mean(), y, xerr=hw, fmt="o", ms=5, lw=1, capsize=2, color=color)
        ax.set_ylim(-0.5, 3.5)
    a.axvline(1, color=GREY, ls="--", lw=0.7, zorder=0)
    a.set(xlim=(0.975, 1.23), xlabel="Causal-SNP NCP ratio vs. case/control")
    a.set_title("a   Association signal", loc="left")
    b.set(xlim=(0.06, 0.39), xlabel=r"$R^2$ with true genetic liability")
    b.set_title("b   Information beyond a PGS", loc="left")

    adult = "ADuLT (no family history)"
    full = "LT-FH++ (full CIP)"
    for arm, name in [(adult, "ncpadult"), (full, "ncpfull")]:
        value = [float(r["effN_vs_cc_adjusted"]) for r in pers if r["phenotype"] == arm]
        num[name] = f"{np.mean(value):.3f}"
    added = next(r for r in pers if r["contrast_left"] == adult and r["contrast_right"] == full)
    paired_interval(num, "ncpadded", added["delta_effN_vs_cc_adjusted"], added["delta_effN_vs_cc_adjusted_ci95"])
    pgs_only = [float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS"]
    joint = [float(r["r2_g"]) for r in pgs if r["row_type"] == "replicate" and r["arm"] == "PGS + LT-FH joint"]
    num["rspgs"] = f"{np.mean(pgs_only):.3f}"
    num["rsjoint"] = f"{np.mean(joint):.3f}"
    added = next(r for r in pgs if r["comparison"] == "PGS + LT-FH joint - PGS" and r["metric"] == "r2_g")
    paired_interval(num, "rsadded", added["delta_mean"], added["delta_ci95"])

    trend = max(rows("bench_confounding.csv"), key=lambda r: float(r["trend_R"]))
    for key, name in [("single_K", "lgcsingle"), ("cohort", "lgccohort")]:
        num[name] = f"{float(trend[f'lgc_strat_{key}']):.2f}"
        num[f"{name}se"] = f"{float(trend[f'se_lgc_strat_{key}']):.2f}"
    save(fig, "overview_power.pdf")


def fig_demo(num, demo):
    sc, stg = demo["scatter"], demo["stages"]
    cip, gwas, prediction, fit = (stg[key] for key in ("cip", "gwas_scores", "prediction_scores", "fit_h2"))
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.55, 2.45), layout="constrained")

    a.plot(sc["cip_age"], 100 * np.array(sc["cip_true"]), color=GREY, lw=1.1,
           linestyle="--", label="Generating curve")
    a.plot(sc["cip_age"], 100 * np.array(sc["cip_est"]), color=BLUE, lw=1.2, label="Historical estimate")
    a.set(xlim=(0, 70), ylim=(0, 9.2), xlabel="Age (years)", ylabel="Cumulative incidence (%)")
    a.xaxis.set_major_locator(MultipleLocator(20))
    a.legend(loc="upper left", handlelength=1.3, labelspacing=0.4)
    a.set_title("a   Estimate incidence", loc="left")

    truth, score, case = np.array(sc["truth"]), np.array(sc["score"]), np.array(sc["case"], dtype=bool)
    bounds = [score.min(), score.max()]
    b.plot(bounds, bounds, color=GREY, lw=0.7, ls="--", zorder=0)
    b.scatter(score[~case], truth[~case], s=3.5, color=GREY, alpha=0.35, linewidths=0, label="Undiagnosed")
    b.scatter(score[case], truth[case], s=6, color=BLUE, alpha=0.65, linewidths=0, label="Diagnosed")
    b.set(xlabel="LTpred score", ylabel="True genetic liability")
    b.legend(loc="lower right", markerscale=1.6, handletextpad=0.15, labelspacing=0.4)
    b.set_title("b   Construct a phenotype", loc="left")

    people = np.array(prediction["decile_people"])
    cases = np.array(prediction["decile_cases"])
    rates = np.divide(100 * cases, people, where=people > 0, out=np.full(len(people), np.nan))
    c.bar(np.arange(1, 11), rates, 0.72, color=[MUTED_BLUE] * 9 + [BLUE], zorder=2)
    overall = 100 * cases.sum() / people.sum()
    c.axhline(overall, color=GREY, lw=1, ls="--")
    c.annotate("Overall", xy=(1, overall), xytext=(0, 3), textcoords="offset points", fontsize=7.5)
    c.set(xticks=[1, 5, 10], xlabel="Score decile at age 40", ylabel="Diagnosed by age 70 (%)")
    c.yaxis.set_major_locator(MultipleLocator(5))
    c.set_title("c   Rank future incidence", loc="left")
    save(fig, "overview_demo.pdf")

    p = demo["provenance"]
    num.update({
        "demopeople": fmt_int(demo["register"]["people"]), "democases": fmt_int(demo["register"]["cases"]),
        "demoref": fmt_int(cip["reference_people"]), "demociperr": f"{100 * cip['max_abs_error_to_70']:.2f}",
        "demogwassecs": f"{gwas['seconds']:.1f}", "demorel": fmt_int(gwas["median_relatives"]),
        "demogwascorr": f"{gwas['corr_truth']:.2f}", "democasecorr": f"{gwas['corr_case_status_truth']:.2f}",
        "demoslope": f"{gwas['slope_truth_on_score']:.3f}", "demopredn": fmt_int(prediction["probands"]),
        "demoauc": f"{prediction['auc_future']:.2f}", "demotop": f"{rates[-1]:.1f}",
        "demobottom": f"{rates[0]:.1f}", "demofitn": fmt_int(fit["families"]), "demofith": f"{fit['h2_est']:.2f}",
        "democommit": p["git_commit"][:7], "demorun": p["run_id"], "demoseed": str(p["seed"]),
        "demoload": f"{p['load_avg_1min']:.1f}",
        "demosoft": (f"Python {p['python']}, NumPy {p['numpy']}, SciPy {p['scipy']}, "
                     f"Numba {p['numba']} and phensim {p['phensim']}"),
    })


def main():
    num = {}
    demo = json.loads((EVID / "overview_demo.json").read_text())
    install = json.loads((EVID / "overview_install.json").read_text())
    fig_demo(num, demo)
    fig_speed(num, demo)
    fig_agreement(num, demo)
    fig_power(num)
    num.update({"instcore": f"{install['core']['seconds']:.1f}",
                "instfast": f"{install['fast']['seconds']:.1f}",
                "instsize": f"{install['core']['ltpred_mib']:.2f}",
                "instpython": install["python"], "instcommit": install["git_commit"]})
    TAB.mkdir(exist_ok=True)
    lines = ["% Generated by report/overview_figures.py."]
    lines += [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in sorted(num.items())]
    (TAB / "overview_numbers.tex").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
