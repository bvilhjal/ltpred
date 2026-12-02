"""Draw the figures and number macros for report/ltpred_overview.tex.

Reads the committed benchmark CSVs in benchmarks/ and the two evidence files
written by overview_demo.py and overview_install.sh. Writes
report/figures/overview_*.pdf and report/tables/overview_numbers.tex.
Deterministic: rerunning on unchanged inputs gives byte-identical output.

    python report/overview_figures.py
"""

from __future__ import annotations

import csv
import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402,F401
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
BENCH = HERE.parent / "benchmarks"
EVID = HERE / "evidence"
FIG = HERE / "figures"
TAB = HERE / "tables"

INK = "#1B4F72"       # the methods report's ltink: ltpred
INK_LIGHT = "#7FA7C4"
GREY = "#8C8C8C"
GREY_LIGHT = "#C8C8C8"
TEXT = "#191919"
SERIES = ["#257de0", "#f47230", "#00b894"]   # validated categorical slots 1-3

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True, "axes.unicode_minus": False,
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#555555", "axes.linewidth": 0.6,
    "xtick.color": "#555555", "ytick.color": "#555555",
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.labelcolor": TEXT, "text.color": TEXT,
    "legend.frameon": False, "pdf.fonttype": 42,
})


def rows(name):
    with open(BENCH / name, newline="") as fh:
        return list(csv.DictReader(fh))


def mean_se(v):
    v = [float(x) for x in v]
    return st.mean(v), (st.stdev(v) / len(v) ** 0.5 if len(v) > 1 else 0.0)


def panel_label(ax, s):
    ax.text(-0.02, 1.04, s, transform=ax.transAxes, fontfamily="cmb10", fontsize=9,
            ha="right", va="bottom")


def save(fig, name):
    FIG.mkdir(exist_ok=True)
    fig.savefig(FIG / name, metadata={"CreationDate": None})
    plt.close(fig)


def fmt_int(x):
    return f"{int(round(x)):,}".replace(",", "{,}")


# ---------------------------------------------------------------- speed
def fig_speed(num):
    four = rows("bench_ltfhplus_compare.csv")
    one = rows("bench_ltfhplus_compare_1thread.csv")
    arms = [("ltfhplus", "LTFHPlus 2.2.0 Gibbs (R)", False),
            ("ltfgrs_pa", "LTFGRS 1.0.1 PA (R)", False),
            ("ltpred_gibbs", "ltpred Gibbs", True),
            ("ltpred_pa", "ltpred PA", True)]
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.45),
                               gridspec_kw={"width_ratios": [1.25, 1]})
    fig.subplots_adjust(left=0.215, right=0.985, bottom=0.18, top=0.86, wspace=0.42)
    y = np.arange(len(arms))[::-1]
    h = 0.36
    for i, (key, label, ours) in enumerate(arms):
        m4, _ = mean_se(r[f"ms_per_fam_{key}"] for r in four)
        m1, _ = mean_se(r[f"ms_per_fam_{key}"] for r in one)
        c4, c1 = (INK, INK_LIGHT) if ours else (GREY, GREY_LIGHT)
        a.barh(y[i] + h / 2, m4, h * 0.92, color=c4, log=True, left=1e-3)
        a.barh(y[i] - h / 2, m1, h * 0.92, color=c1, log=True, left=1e-3)
        for val, yy in ((m4, y[i] + h / 2), (m1, y[i] - h / 2)):
            a.text(val * 1.25, yy, f"{val:.3g}", va="center", fontsize=6.5, color=TEXT)
        num[f"ms{key.replace('_', '')}four"] = f"{m4:.3g}"
        num[f"ms{key.replace('_', '')}one"] = f"{m1:.3g}"
    a.set_yticks(y)
    a.set_yticklabels([lab for _, lab, _ in arms])
    a.set_xscale("log")
    a.set_xlim(1e-3, 400)
    a.set_xlabel("milliseconds per family (log scale)")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    a.text(0.98, 0.02, "dark: 4 Numba threads\nlight: 1 thread\nR packages: 1 worker",
           transform=a.transAxes, ha="right", va="bottom", fontsize=6.5, color="#555555")
    panel_label(a, "a")
    a.set_title("Same 200 families, same bounds", loc="left")

    fold_pa = mean_se(float(r["seconds_ltfgrs_pa"]) / float(r["seconds_ltpred_pa"]) for r in one)
    fold_g1 = mean_se(float(r["seconds_ltfhplus"]) / float(r["seconds_ltpred_gibbs"]) for r in one)
    fold_g4 = mean_se(float(r["seconds_ltfhplus"]) / float(r["seconds_ltpred_gibbs"]) for r in four)
    num["foldpaone"] = fmt_int(fold_pa[0])
    num["lockgibbs"] = f"{min(float(r['corr_gibbs_ltfhplus']) for r in four):.4f}"
    num["lockpa"] = f"{min(float(r['corr_pa_ltfgrs']) for r in four):.4f}"
    num["lockparmse"] = f"{max(float(r['rmse_pa_ltfgrs']) for r in four):.5f}"
    pc = rows("bench_personalised_compare.csv")
    num["lockpersgibbs"] = f"{min(float(r['corr_with_truth']) for r in pc if r['estimator'] == 'lock_gibbs_ltfhplus'):.4f}"
    mant, ex = f"{max(float(r['rmse']) for r in pc if r['estimator'] == 'lock_pa_mixture_ltfgrs'):.0e}".split("e")
    num["lockmixrmse"] = f"{mant}\\times10^{{{int(ex)}}}"
    num["foldgibbsone"] = f"{fold_g1[0]:.2f}"
    num["foldgibbsfour"] = f"{fold_g4[0]:.1f}"

    pop = [r for r in rows("bench_population_scale.csv") if r["arm"] == "register"]
    n = np.array([float(r["n"]) for r in pop])
    s = np.array([float(r["seconds"]) for r in pop])
    rate = n.sum() / s.sum()
    xx = np.linspace(0, 360_000, 50)
    b.plot(xx / 1e3, xx / rate, color=INK, lw=1, ls=(0, (3, 2)))
    b.plot(n / 1e3, s, "o", ms=4.5, color=INK, mec="white", mew=0.8)
    b.annotate(f"{fmt_int(rate).replace('{,}', ',')} probands/s\n(two generations,\nup to 2nd degree)",
               xy=(200, s[-1]), xytext=(150, 6), fontsize=6.5, color=TEXT,
               arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5))
    demo = json.loads((EVID / "overview_demo.json").read_text())
    g = demo["stages"]["gwas_scores"]
    b.plot(g["probands"] / 1e3, g["seconds"], "D", ms=4, color=SERIES[1], mec="white", mew=0.8)
    b.annotate("worked example, Section 4\n(three generations,\nup to 3rd degree)",
               xy=(g["probands"] / 1e3, g["seconds"]), xytext=(12, 40), fontsize=6.5,
               arrowprops=dict(arrowstyle="-", color="#777777", lw=0.5))
    b.set_xlim(0, 360)
    b.set_ylim(0, 55)
    b.set_xlabel("probands scored (thousands)")
    b.set_ylabel("wall time (s)")
    panel_label(b, "b")
    b.set_title("Register scoring, one machine", loc="left")
    num["popratephr"] = fmt_int(rate)
    num["popsecs"] = f"{s[-1]:.0f}"
    num["popn"] = fmt_int(n[-1])
    num["poprss"] = fmt_int(float(pop[-1]["peak_rss_mib"]))
    save(fig, "overview_speed.pdf")


# ---------------------------------------------------------------- agreement
def fig_agreement(num):
    demo = json.loads((EVID / "overview_demo.json").read_text())
    sc, eng = demo["scatter"], demo["engines"]
    acc = rows("bench_accuracy.csv")
    fig, (a, b) = plt.subplots(1, 2, figsize=(6.2, 2.45))
    fig.subplots_adjust(left=0.09, right=0.985, bottom=0.18, top=0.86, wspace=0.38)
    pa, gb = np.array(sc["pa"]), np.array(sc["gibbs"])
    lim = (min(pa.min(), gb.min()) - 0.05, max(pa.max(), gb.max()) + 0.05)
    a.plot(lim, lim, color=GREY_LIGHT, lw=0.8, zorder=0)
    a.scatter(gb, pa, s=7, color=INK, alpha=0.55, linewidths=0)
    a.set_xlim(lim)
    a.set_ylim(lim)
    a.set_xlabel("Gibbs sampler score")
    a.set_ylabel("Pearson-Aitken score")
    a.text(0.04, 0.96, f"corr = {eng['corr_pa_gibbs']:.5f}\nRMSE = {eng['rmse_pa_gibbs']:.4f}\n"
           f"{eng['families']:,} families",
           transform=a.transAxes, va="top", fontsize=6.5)
    a.set_aspect("equal", adjustable="box")
    panel_label(a, "a")
    a.set_title("Two engines, one answer", loc="left")

    structs = ["parents", "parents+sibs", "extended"]
    names = {"parents": "parents", "parents+sibs": "parents\n+ 2 siblings", "extended": "extended"}
    present = [s for s in structs if any(r["structure"] == s for r in acc)]
    if len(present) != 3:
        present = sorted({r["structure"] for r in acc})
    for i, s in enumerate(present):
        v = np.array([float(r["gibbs_pa_corr"]) for r in acc if r["structure"] == s])
        jitter = (np.arange(v.size) - (v.size - 1) / 2) * 0.05
        b.scatter(i + jitter, v, s=14, color=INK, linewidths=0.6, edgecolors="white")
    b.set_xticks(range(len(present)))
    b.set_xticklabels([names.get(s, s) for s in present])
    b.set_ylim(0.9990, 1.0001)
    b.set_yticks([0.999, 0.9994, 0.9998, 1.0])
    b.set_ylabel("corr(PA, Gibbs)")
    b.set_xlim(-0.6, len(present) - 0.4)
    b.axhline(1.0, color=GREY_LIGHT, lw=0.8, zorder=0)
    panel_label(b, "b")
    b.set_title("27 cells: $h^2$ 0.2/0.5/0.8, $K$ 0.01/0.05/0.2", loc="left")
    allc = [float(r["gibbs_pa_corr"]) for r in acc]
    num["accmin"] = f"{min(allc):.4f}"
    num["enginecorr"] = f"{eng['corr_pa_gibbs']:.5f}"
    num["enginermse"] = f"{eng['rmse_pa_gibbs']:.4f}"
    num["engineparmseqd"] = f"{eng['rmse_pa_quadrature']:.4f}"
    num["enginegbrmseqd"] = f"{eng['rmse_gibbs_quadrature']:.4f}"
    num["enginegibbss"] = f"{eng['gibbs_seconds']:.1f}"
    num["enginepams"] = f"{1e3 * eng['pa_seconds']:.0f}"
    num["engineqdms"] = f"{1e3 * eng['quadrature_seconds']:.0f}"
    num["enginefam"] = fmt_int(eng["families"])
    save(fig, "overview_agreement.pdf")


# ---------------------------------------------------------------- power
def fig_power(num):
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.2, 2.35),
                                  gridspec_kw={"width_ratios": [1.1, 1, 1.05]})
    fig.subplots_adjust(left=0.14, right=0.985, bottom=0.2, top=0.85, wspace=0.6)

    pers = [r for r in rows("bench_ltfhpp_personalization.csv")
            if r["row_type"] == "replicate" and r["scenario"] == "integrated_age_sex_cohort"]
    arms = [("case/control", "case/control"), ("ADuLT (no family history)", "ADuLT"),
            ("LT-FH (single K)", "LT-FH"), ("LT-FH++ (full CIP)", "LT-FH++")]
    y = np.arange(len(arms))[::-1]
    for i, (key, lab) in enumerate(arms):
        m, se = mean_se(r["effN_vs_cc_adjusted"] for r in pers if r["phenotype"] == key)
        col = GREY if key == "case/control" else INK
        a.barh(y[i], m - 0.9, 0.62, left=0.9, color=col)
        if se:
            a.errorbar(m, y[i], xerr=1.96 * se, color=TEXT, lw=0.7, capsize=1.5)
        a.text(m + 1.96 * se + 0.008, y[i], f"{m:.3f}", va="center", fontsize=6.5)
        num["ncp" + lab.replace("/", "").replace("-", "").replace("+", "p").lower()] = f"{m:.3f}"
    a.set_yticks(y)
    a.set_yticklabels([lab for _, lab in arms])
    a.set_xlim(0.9, 1.3)
    a.set_xticks([0.9, 1.0, 1.1, 1.2, 1.3])
    a.set_xlabel("GWAS noncentrality vs case/control")
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    panel_label(a, "a")
    a.set_title("GWAS power", loc="left")

    conf = rows("bench_confounding.csv")
    R = [float(r["trend_R"]) for r in conf]
    series = [("lgc_strat_single_K", "one threshold", SERIES[1], "s"),
              ("lgc_strat_casecontrol", "case/control", GREY, "^"),
              ("lgc_strat_cohort", "cohort thresholds", SERIES[0], "o")]
    for key, lab, col, mk in series:
        m = [float(r[key]) for r in conf]
        se = [float(r["se_" + key]) for r in conf]
        b.errorbar(R, m, yerr=1.96 * np.array(se), color=col, marker=mk, ms=3.5, lw=1,
                   capsize=1.5, mec="white", mew=0.5)
        b.text(R[-1] + 0.3, m[-1] + (0.9 if key == "lgc_strat_cohort" else 0), lab, va="center", fontsize=6.5)
    b.axhline(1, color=GREY_LIGHT, lw=0.8, zorder=0)
    b.set_xlim(0.8, 5.9)
    b.set_xticks([1, 2, 3, 4])
    b.set_ylim(0, 18)
    b.set_xlabel("prevalence ratio across 30 birth years")
    b.set_ylabel(r"$\lambda_{GC}$, cohort-linked SNPs")
    panel_label(b, "b")
    b.set_title("Confounding by birth cohort", loc="left")
    num["lgcsingle"] = f"{float(conf[-1]['lgc_strat_single_K']):.1f}"
    num["lgccohort"] = f"{float(conf[-1]['lgc_strat_cohort']):.2f}"
    num["lgccc"] = f"{float(conf[-1]['lgc_strat_casecontrol']):.1f}"

    pgs = [r for r in rows("bench_pgs_comparison.csv") if r["row_type"] == "replicate"]
    arms = [("case/control", "case/\ncontrol", GREY), ("LT-FH (PA)", "LT-FH", INK),
            ("PGS", "PGS", INK_LIGHT), ("PGS + LT-FH joint", "both", SERIES[1])]
    for i, (key, lab, col) in enumerate(arms):
        m, se = mean_se(r["r2_g"] for r in pgs if r["arm"] == key)
        c.bar(i, m, 0.66, color=col)
        c.errorbar(i, m, yerr=1.96 * se, color=TEXT, lw=0.7, capsize=1.5)
        c.text(i, m + 0.03, f"{m:.2f}", ha="center", fontsize=6.5)
        num["rsq" + {"case/control": "cc", "LT-FH (PA)": "fh", "PGS": "pgs",
                     "PGS + LT-FH joint": "joint"}[key]] = f"{m:.3f}"
    c.set_xticks(range(len(arms)))
    c.set_xticklabels([lab for _, lab, _ in arms], fontsize=6.5)
    c.tick_params(axis="x", length=0)
    c.set_ylim(0, 0.42)
    c.set_ylabel(r"$R^2$ with true genetic liability")
    panel_label(c, "c")
    c.set_title("Adds to a PGS", loc="left")
    save(fig, "overview_power.pdf")


# ---------------------------------------------------------------- demo
def fig_demo(num):
    demo = json.loads((EVID / "overview_demo.json").read_text())
    sc, stg = demo["scatter"], demo["stages"]
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(6.2, 2.25))
    fig.subplots_adjust(left=0.075, right=0.985, bottom=0.2, top=0.85, wspace=0.42)

    a.plot(sc["cip_age"], np.array(sc["cip_true"]) * 100, color=GREY_LIGHT, lw=3, label="generating")
    a.plot(sc["cip_age"], np.array(sc["cip_est"]) * 100, color=INK, lw=1, label="estimated")
    a.set_xlabel("age (years)")
    a.set_ylabel("cumulative incidence (%)")
    a.set_xlim(0, 70)
    a.set_ylim(0, 9)
    a.legend(loc="upper left", handlelength=1.4)
    panel_label(a, "a")
    a.set_title("Incidence from the register", loc="left")

    t, s, case = np.array(sc["truth"]), np.array(sc["score"]), np.array(sc["case"]) == 1
    b.scatter(t[~case], s[~case], s=5, color=GREY, alpha=0.45, linewidths=0, label="not diagnosed")
    b.scatter(t[case], s[case], s=7, color=INK, alpha=0.8, linewidths=0, label="diagnosed")
    b.set_xlabel("true genetic liability")
    b.set_ylabel("ltpred score (GWAS use)")
    b.legend(loc="upper left", handletextpad=0.1, markerscale=1.8)
    b.text(0.97, 0.04, f"corr = {stg['gwas_scores']['corr_truth']:.2f}", transform=b.transAxes,
           ha="right", fontsize=6.5)
    panel_label(b, "b")
    b.set_title("Score tracks the truth", loc="left")

    rates = np.array(stg["prediction_scores"]["future_rate_by_decile"]) * 100
    c.bar(np.arange(1, 11), rates, 0.74, color=[INK if i == 9 else INK_LIGHT for i in range(10)])
    c.axhline(100 * stg["prediction_scores"]["future_cases"] / stg["prediction_scores"]["probands"],
              color=GREY, lw=0.8, ls=(0, (3, 2)))
    c.set_xticks([1, 5, 10])
    c.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(5))
    c.text(0.6, 100 * stg["prediction_scores"]["future_cases"] / stg["prediction_scores"]["probands"] + 0.4,
           "all", fontsize=6.5, color="#555555")
    c.set_xlabel("decile of score at age 40")
    c.set_ylabel("diagnosed age 40-70 (%)")
    panel_label(c, "c")
    c.set_title("Predicts later diagnosis", loc="left")
    save(fig, "overview_demo.pdf")

    p = stg["prediction_scores"]
    num.update({
        "demopeople": fmt_int(demo["register"]["people"]), "democases": fmt_int(demo["register"]["cases"]),
        "democipmaxerr": f"{100 * stg['cip']['max_abs_error_to_70']:.2f}",
        "demogwassecs": f"{stg['gwas_scores']['seconds']:.0f}",
        "demogwasrate": fmt_int(stg["gwas_scores"]["per_second"]),
        "demorel": f"{stg['gwas_scores']['median_relatives']:.0f}",
        "demogwascorr": f"{stg['gwas_scores']['corr_truth']:.2f}",
        "democasecorr": f"{stg['gwas_scores']['corr_case_status_truth']:.2f}",
        "demoslope": f"{stg['gwas_scores']['slope_truth_on_score']:.2f}",
        "demopredn": fmt_int(p["probands"]), "demopredsecs": f"{p['seconds']:.0f}",
        "demopredcorr": f"{p['corr_truth']:.2f}", "demoauc": f"{p['auc_future']:.2f}",
        "demotop": f"{100 * p['future_rate_top_decile']:.1f}",
        "demobottom": f"{100 * p['future_rate_by_decile'][0]:.1f}",
        "demofuture": fmt_int(p["future_cases"]),
        "demofitn": fmt_int(stg["fit_h2"]["families"]), "demofith": f"{stg['fit_h2']['h2_est']:.2f}",
        "demofitsecs": f"{stg['fit_h2']['seconds']:.1f}",
        "demototal": f"{demo['provenance']['total_seconds']:.0f}",
        "demorss": fmt_int(demo["provenance"]["peak_rss_mib"]),
        "demoload": f"{demo['provenance']['load_avg_1min']:.1f}",
        "democommit": demo["provenance"]["git_commit"],
        "demoimport": f"{demo['provenance']['import_seconds']:.2f}",
        "demosoft": (f"Python {demo['provenance']['python']}, NumPy {demo['provenance']['numpy']}, "
                     f"SciPy {demo['provenance']['scipy']}, Numba {demo['provenance']['numba']}"),
    })


def install_numbers(num):
    ins = json.loads((EVID / "overview_install.json").read_text())
    num.update({
        "instcore": f"{ins['core']['seconds']:.0f}", "instfast": f"{ins['fast']['seconds']:.0f}",
        "instpkgmib": f"{ins['core']['ltpred_mib']:.1f}",
        "instenvmib": f"{ins['core']['site_packages_mib']:.0f}",
        "insttests": ins["tests"]["summary"].split(" in ")[0].replace(",", ";"),
        "insttestsecs": f"{ins['tests']['seconds']:.0f}",
        "instpython": ins["python"], "instcommit": ins["git_commit"],
    })


def main():
    num = {}
    fig_speed(num)
    fig_agreement(num)
    fig_power(num)
    fig_demo(num)
    install_numbers(num)
    TAB.mkdir(exist_ok=True)
    lines = ["% generated by report/overview_figures.py; do not edit"]
    lines += [f"\\newcommand{{\\N{k}}}{{{v}}}" for k, v in sorted(num.items())]
    (TAB / "overview_numbers.tex").write_text("\n".join(lines) + "\n")
    print(f"{len(num)} macros, 4 figures")


if __name__ == "__main__":
    main()
