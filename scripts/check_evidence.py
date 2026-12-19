#!/usr/bin/env python3
"""Check the benchmark claims that define the public release snapshot.

The evidence ledger (``benchmarks/RESULTS.md``), the static paper tables the
methods report inputs, the report source and the tracked PDF must agree with
the committed CSV and JSON artifacts. Check the PA accuracy and array-API
scaling ranges in ``docs/estimation.md`` and the run references in the
benchmark manifest. The capsule checks verify recorded provenance for
``results.json`` capsules and archived artifact hashes for joint-pairwise runs.
"""

import csv
import hashlib
import json
import math
import re
import statistics
import subprocess
import sys
from datetime import date
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "benchmarks" / "RESULTS.md"
DOCS_ESTIMATION = ROOT / "docs" / "estimation.md"
SCALING_CSV = ROOT / "benchmarks" / "bench_scaling.csv"
SCALING_CSV_V040_SHA256 = "86cb8bd08b20b0c95e4f6ac23460761290d56efd32fcf3dbdc25a70411e0e532"
REPORT_TEX = ROOT / "report" / "ltpred_methods.tex"
REPORT_PDF = REPORT_TEX.with_suffix(".pdf")


def read(path):
    return path.read_text(encoding="utf-8")


def csv_rows(name):
    with (ROOT / "benchmarks" / name).open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def one(rows, **wanted):
    found = [row for row in rows
             if all(row[key] == str(value) for key, value in wanted.items())]
    if len(found) != 1:
        raise AssertionError(f"expected one row for {wanted}, found {len(found)}")
    return found[0]


def mean_se(rows, key):
    values = [float(row[key]) for row in rows]
    return statistics.fmean(values), statistics.stdev(values) / math.sqrt(len(values))


def require(path, *snippets):
    text = read(path)
    missing = [snippet for snippet in snippets if snippet not in text]
    if missing:
        raise AssertionError(f"{path.relative_to(ROOT)} missing {missing!r}")


def check_run_index():
    """Resolve each CSV link to the command that wrote these exact bytes."""
    directory = ROOT / "benchmarks"
    links = {}
    for line, record in enumerate(read(directory / "run_manifest.jsonl").splitlines(), 1):
        row = json.loads(record)
        if row["wrapper_exit_code"] or not row["command"] or not row["environment"]:
            continue
        for artifact in row["artifacts"]:
            name = artifact["path"]
            path = directory / name
            if (path.suffix == ".csv" and path.is_file()
                    and hashlib.sha256(path.read_bytes()).hexdigest() == artifact["sha256"]):
                revision = row["source"]["commit"][:7]
                links[name] = (f"| `{name}` | `{revision}` | "
                               f"[line {line}](run_manifest.jsonl#L{line}) |")
    index = read(directory / "MANIFEST.md")
    listed = [s for s in index.splitlines() if "](run_manifest.jsonl#L" in s]
    if not links or sorted(links.values()) != sorted(listed):
        raise AssertionError("MANIFEST.md does not match the CSVs and run_manifest.jsonl")
    return len(links)


def check_scaling():
    rows = csv_rows("bench_scaling.csv")
    sizes = [row for row in rows if row["axis"] == "family_size"]
    speedups = [float(row["speedup"]) for row in sizes]
    speed_range = f"{min(speedups):.0f}–{max(speedups):.0f}×"
    require(RESULTS, f"**{speed_range} faster**", f"**{speed_range}** object-path")

    counts = [row for row in rows if row["axis"] == "n_fam"]
    for row in counts:
        expected = (
            f'| {int(row["value"]):,} | {float(row["fam_per_s_gibbs"]):,.0f} | '
            f'{float(row["fam_per_s_pa"]):,.0f} | '
            f'{float(row["fam_per_s_pa_array"]) / 1e6:.2f} M | '
            f'{float(row["speedup"]):.0f}× |'
        )
        require(RESULTS, expected)

    labels = {
        "2": "parents", "3": "+ sibling", "5": "+ two grandparents",
        "7": "extended", "10": "extended + aunts",
    }
    for row in sizes:
        t_pa = float(row["t_pa"])
        pa = f"{t_pa:.5f}" if t_pa < 0.01 else f"{t_pa:.4f}"
        expected = (
            f'| {row["value"]} | {labels[row["value"]]} | '
            f'{float(row["t_gibbs"]):.2f} s | {pa} s | '
            f'{float(row["t_pa_array"]):.5f} s | {float(row["speedup"]):.0f}× |'
        )
        require(RESULTS, expected)

    lo, hi = min(speedups), max(speedups)
    require(ROOT / "paper/tables/headlines.tex",
            f"{lo:.0f}--{hi:.0f}$\\times$")
    require(REPORT_TEX, f"${lo:.0f}$--${hi:.0f}\\times$")
    return speed_range, lo, hi


def check_scaling_prose():
    """Pin the array-API prose in docs/estimation.md to the scaling CSV.

    docs/estimation.md repeats these ledger numbers rather than linking them, so its
    rounded ranges, its thread count and its vintage attribution are asserted
    here: a regenerated grid cannot silently strand the sentence (review
    2026-09e, T1-1)."""
    rows = csv_rows("bench_scaling.csv")
    speed = [float(row["pa_array_speedup"]) for row in rows]
    throughput = [float(row["fam_per_s_pa_array"]) for row in rows]
    assert all(int(row["threads"]) == 4 for row in rows), "scaling grid is no longer a four-thread measurement"
    require(DOCS_ESTIMATION,
            f"{min(speed):.0f}–{max(speed):.0f}× faster than the object path at "
            f"{min(throughput) / 1e6:.2f}–{max(throughput) / 1e6:.2f} million")
    # Content pin, not a tag lookup: the grid is byte-identical to the one
    # regenerated at v0.4.0 (commit 1684fc5), and a hash survives history
    # rewrites and clones without tags.
    digest = hashlib.sha256(SCALING_CSV.read_bytes()).hexdigest()
    if digest != SCALING_CSV_V040_SHA256:
        raise AssertionError(
            "bench_scaling.csv changed since v0.4.0: re-quote "
            "docs/estimation.md and report/ltpred_methods.tex from the new "
            "grid (and update this pin)")
    require(DOCS_ESTIMATION, "shipped with v0.4.0 (four threads")
    require(REPORT_TEX, "as measured at v0.4.0", "on four threads")
    return f"{min(speed):.1f}–{max(speed):.1f}× (v0.4.0 prose pinned)"


def check_capsule_integrity():
    """Every committed results.json capsule: internal hash and one thread.

    Generalises the v0.6.1-only discipline (review 2026-09e, T2-2): each
    capsule must carry its own SHA-256 in provenance.json when one exists,
    and any thread variables it records must all be 1; a capsule recording
    none passes unchecked."""
    capsules = sorted((ROOT / "benchmarks" / "results").glob("*/results.json"))
    assert capsules, "no results.json capsules under benchmarks/results/"
    for artifact_path in capsules:
        provenance_path = artifact_path.parent / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(read(provenance_path))
            digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            assert digest == provenance["results_sha256"], (
                f"{artifact_path.parent.name}: results.json does not match its "
                "recorded SHA-256")
        artifact = json.loads(read(artifact_path))
        threads = artifact.get("thread_variables")
        if threads:
            assert set(threads.values()) == {"1"}, (
                f"{artifact_path.parent.name}: not a one-thread measurement")
        guard = artifact.get("power_guard")
        if guard:
            # bench_time_memory.py applies the AC-power guard on macOS only and
            # records "not_applicable" elsewhere; any other status is a failure.
            assert guard.get("status") in ("passed", "not_applicable"), (
                f"{artifact_path.parent.name}: power guard not passed")
    return [path.parent.name for path in capsules]


def check_joint_pairwise_capsules():
    root = ROOT / "benchmarks" / "results"
    capsules = ("2026-09-16-joint-pairwise", "2026-09-16-joint-pairwise-nulls")
    for name in capsules:
        capsule = root / name
        manifest = json.loads(read(capsule / "manifest.json"))
        hashes = manifest["archived_artifact_sha256"]
        expected = {"replicates.json", "summary.json"}
        if name == capsules[0]:
            expected.add("bench_pairwise_multi-vs-d4aa91e.diff")
        if set(hashes) != expected:
            raise AssertionError(f"{name}: expected archived hashes for {sorted(expected)}")
        for path, digest in hashes.items():
            if hashlib.sha256((capsule / path).read_bytes()).hexdigest() != digest:
                raise AssertionError(f"{name}/{path}: archived SHA-256 differs")
    return capsules


def check_pa_robustness():
    rows = csv_rows("bench_pa_robustness.csv")
    agrees = [float(row["agree"]) for row in rows if row.get("agree")]
    if not agrees:
        raise AssertionError("bench_pa_robustness.csv has no agreement values")
    worst = min(agrees)
    # Four-decimal *floor*, not round: 0.99916 rounds to 0.9992, which is how
    # the methods note previously contradicted its own worst-seed parenthetical.
    floor = f"{int(worst * 10_000) / 10_000:.4f}"
    seed5 = f"{worst:.5f}"
    require(RESULTS, f"at least {floor}", f"worst single-seed {seed5}")
    require(REPORT_TEX, f"$\\ge {floor}$", seed5)
    accuracy = csv_rows("bench_accuracy.csv")
    minimum = min(float(row["gibbs_pa_corr"]) for row in accuracy)
    require(DOCS_ESTIMATION, f"§1 was {minimum:.5f}", f"§14 was {seed5}")
    return floor, seed5


def check_ipw():
    rows = csv_rows("bench_ascertainment.csv")
    case_control = one(rows, arm="ipw", scheme="case_control")
    enriched = one(rows, arm="ipw", scheme="enriched_20")
    if case_control["n_fam"] != enriched["n_fam"]:
        raise AssertionError("IPW headline rows use different sample sizes")
    n_fam = int(case_control["n_fam"])
    cc = f'{float(case_control["fitted_mean"]):.3f}'
    en = f'{float(enriched["fitted_mean"]):.3f}'

    require(RESULTS, f"**{cc}**", f"**{en}**", f"N = {n_fam:,}")
    require(ROOT / "paper/tables/headlines.tex", cc, f"N = {n_fam:,}")
    tex_n = f"{n_fam:,}".replace(",", "{,}")
    require(REPORT_TEX, f"${cc}$", f"${en}$", f"${tex_n}$")
    return cc, en, n_fam


def check_r_provenance(rows, threads):
    provenance = [
        "ltfhplus_seed", "r_version", "r_rng_kind", "python_version",
        "numpy_version", "numba_version", "numba_threads",
        "omp_num_threads", "openblas_num_threads",
    ]
    if not rows or any(not row.get(key) for row in rows for key in provenance):
        raise AssertionError("R-lock rows lack seed, runtime or thread provenance")
    seeds = [row["ltfhplus_seed"] for row in rows]
    if len(set(seeds)) != len(seeds):
        raise AssertionError("R-lock LTFHPlus seeds are not unique by replicate")
    for key in ["r_version", "r_rng_kind", "python_version", "numpy_version",
                "numba_version"]:
        if len({row[key] for row in rows}) != 1:
            raise AssertionError(f"R-lock {key} changes within one comparison")
    expected_threads = (str(threads), str(threads), "1")
    for row in rows:
        observed = (row["numba_threads"], row["omp_num_threads"],
                    row["openblas_num_threads"])
        if observed != expected_threads or row["ltfhplus_workers"] != "1":
            raise AssertionError(
                f"R-lock thread provenance is {observed}, expected {expected_threads}"
            )


def check_r_lock():
    rows = csv_rows("bench_ltfhplus_compare.csv")
    rows_one = csv_rows("bench_ltfhplus_compare_1thread.csv")
    check_r_provenance(rows, 4)
    check_r_provenance(rows_one, 1)

    gibbs, gibbs_se = mean_se(rows, "fold_ltfhplus_over_gibbs")
    pa, pa_se = mean_se(rows, "fold_ltfgrs_over_pa")
    gibbs_one, gibbs_one_se = mean_se(rows_one, "fold_ltfhplus_over_gibbs")
    pa_one, pa_one_se = mean_se(rows_one, "fold_ltfgrs_over_pa")
    detailed = {
        "gibbs": f"{gibbs:.3f} ± {gibbs_se:.3f}×",
        "pa": f"{pa:.0f} ± {pa_se:.0f}×",
        "gibbs_one": f"{gibbs_one:.3f} ± {gibbs_one_se:.3f}×",
        "pa_one": f"{pa_one:.0f} ± {pa_one_se:.0f}×",
    }

    corr, _ = mean_se(rows, "corr_gibbs_ltfhplus")
    rmse, rmse_se = mean_se(rows, "rmse_gibbs_ltfhplus")
    require(RESULTS, *detailed.values(),
            f"corr = {corr:.4f}, RMSE = {rmse:.4f} ± {rmse_se:.4f}")
    require(ROOT / "paper/tables/headlines.tex", f"{gibbs:.2f} $\\pm$", f"{pa:.0f} $\\pm$")
    require(REPORT_TEX, f"{gibbs:.2f}", f"{pa:.0f}",
            f"{gibbs_one:.3f}", f"{pa_one:.0f}")
    return {
        "details": detailed, "gibbs": gibbs, "pa": pa,
        "gibbs_one": gibbs_one, "pa_one": pa_one,
    }


def check_register_and_warmup():
    """Compute uncertainty before rounding (Tables 21, 30.4 and 30.5)."""
    from scipy.stats import t

    delta = [r for r in csv_rows("bench_register_pipeline.csv")
             if r["metric"] == "part1_delta_corr_degree3_minus_degree1"]
    mean, se = mean_se(delta, "value")
    half = t.ppf(.975, len(delta) - 1) * se
    require(RESULTS, f"| degree 3 − degree 1, corr | **{mean:+.4f} ± {se:.4f}** "
            f"| [{mean-half:+.3f}, {mean+half:+.3f}] |")
    rows = csv_rows("bench_ltfhplus_compare_1thread_20261206.csv")
    corr, cse = mean_se(rows, "corr_pa_ltfgrs")
    rmse, rse = mean_se(rows, "rmse_pa_ltfgrs")
    warm, wse = mean_se(rows, "seconds_ltfhplus")
    first, fse = mean_se(rows, "seconds_ltfhplus_warmup_full")
    require(RESULTS,
            f"| ltpred PA vs LTFGRS 1.2.0 PA | {corr:.4f} ± {cse:.4f} | {rmse:.5f} ± {rse:.5f} |",
            f"| LTFHPlus 2.2.0 Gibbs | {warm:.3f} ± {wse:.3f} | {first:.3f} ± {fse:.3f} |")


def check_pgs():
    rows = csv_rows("bench_pgs_comparison.csv")
    replicates = [row for row in rows if row["row_type"] == "replicate"]
    joint_rows = [row for row in replicates if row["arm"] == "PGS + LT-FH joint"]
    if not joint_rows or any(row["joint_fit_design"] !=
                             "seeded_shuffled_test_kfold_ols" for row in joint_rows):
        raise AssertionError("PGS joint rows are not the expected cross-fitted design")
    if any(int(row["joint_folds"]) < 2 or not row["joint_seed"]
           for row in joint_rows):
        raise AssertionError("PGS joint rows lack folds or seeds")
    if len({row["joint_seed"] for row in joint_rows}) != len(joint_rows):
        raise AssertionError("PGS joint-fold seeds are not independent by replicate")

    joint, joint_se = mean_se(joint_rows, "r2_g")
    pgs, pgs_se = mean_se(
        [row for row in replicates if row["arm"] == "PGS"], "r2_g")
    fh, fh_se = mean_se(
        [row for row in replicates if row["arm"] == "LT-FH (PA)"], "r2_g")
    headline = f"{joint:.3f} / {pgs:.3f} / {fh:.3f}"
    joint_cell = f"{joint:.3f} ± {joint_se:.3f}"
    require(RESULTS, joint_cell, "cross-fitted")
    require(ROOT / "paper/tables/headlines.tex", headline, "cross-fitted")
    require(ROOT / "paper/tables/pgs_comparison.tex",
            f"{joint:.3f} $\\pm$ {joint_se:.3f}", "cross-fitted")
    require(REPORT_TEX, f"R^{{2}}={joint:.3f}", "cross-fitted OLS")

    contrasts = [row for row in rows if row["row_type"] == "paired_contrast"]
    over_pgs = one(contrasts, comparison="PGS + LT-FH joint - PGS", metric="r2_g")
    over_fh = one(contrasts, comparison="PGS + LT-FH joint - LT-FH (PA)",
                  metric="r2_g")
    increment_pgs = float(over_pgs["delta_mean"])
    increment_pgs_ci = float(over_pgs["delta_ci95"])
    increment_fh = float(over_fh["delta_mean"])
    increment_fh_ci = float(over_fh["delta_ci95"])
    require(RESULTS, f"+{increment_pgs:.4f} ± {increment_pgs_ci:.4f}",
            f"+{increment_fh:.4f} ± {increment_fh_ci:.4f}")
    require(REPORT_TEX, f"+{increment_pgs:.3f}\\pm {increment_pgs_ci:.3f}",
            f"+{increment_fh:.3f}\\pm {increment_fh_ci:.3f}")
    return {
        "headline": headline, "joint": joint, "pgs": pgs, "fh": fh,
        "increment_pgs": increment_pgs, "increment_fh": increment_fh,
    }


def check_paper_tables():
    """Recompute the static LaTeX tables cell by cell from their source CSVs.

    The generator was removed in the 2026-08 lean-down, so these tables are
    edited by hand and can drift from the artifacts they claim to summarise.
    Checking every cell costs nothing and makes a
    transcription slip a release failure rather than a reader's problem."""
    def cells(name, rows, build):
        text = read(ROOT / "paper" / "tables" / f"{name}.tex")
        missing = [(d, s) for row in rows for d, s in build(row) if s not in text]
        if missing:
            raise AssertionError(
                f"paper/tables/{name}.tex does not match its CSV: {missing[:4]!r}")
        return sum(1 for row in rows for _ in build(row))

    def gwas(row):
        yield "chi2", (f'{float(row["mean_chi2_causal"]):.2f} $\\pm$ '
                       f'{float(row["se_mean_chi2_causal"]):.2f}')
        yield "power", (f'{100 * float(row["power_gw"]):.1f} $\\pm$ '
                        f'{100 * float(row["se_power_gw"]):.1f}\\%')
        yield "lambda", (f'{float(row["lambda_gc"]):.3f} $\\pm$ '
                         f'{float(row["se_lambda_gc"]):.3f}')
        if float(row["effN_vs_cc"]) != 1.0:
            yield "ncp", (f'{float(row["effN_vs_cc"]):.3f} $\\pm$ '
                          f'{float(row["se_effN_vs_cc"]):.3f}$\\times$')

    def confounding(row):
        for key in ("cohort", "single_K", "casecontrol"):
            yield key, (f'{float(row[f"lgc_strat_{key}"]):.3f} $\\pm$ '
                        f'{float(row[f"se_lgc_strat_{key}"]):.3f}')

    def heritability(row):
        if row["panel"] != "bias_precision":
            return
        h2, bias = float(row["h2"]), float(row["bias"])
        sd, se = float(row["sd"]), float(row["reported_se"])
        require(RESULTS, f"| {h2:.1f} | {h2 + bias:.3f} | {bias:+.3f} | "
                f"{sd:.3f} | {se:.4f} | {sd / se:.0f}× |")
        yield "mean", f"{h2 + bias:.3f}"
        yield "bias", f"{bias:+.3f}"
        yield "sd", f"{sd:.3f}"
        yield "reported se", f"{se:.4f}"
        yield "ratio", f"{sd / se:.0f}$\\times$"

    gwas_rows = csv_rows("bench_gwas_power.csv")
    labels = {"case_control": "case/control", "oracle (true g)": "oracle true g"}
    for row in gwas_rows:
        label = labels.get(row["phenotype"], "classic " + row["phenotype"])
        formatted = {name: cell.replace(r"$\pm$", "±").replace(r"$\times$", "×")
                     .replace(r"\%", "%") for name, cell in gwas(row)}
        ncp = formatted.get("ncp", "1.00×")
        require(RESULTS, f"| {label} | {formatted['chi2']} | {ncp} | "
                f"{formatted['power']} | {formatted['lambda']} |")

    total = (cells("gwas_power", gwas_rows, gwas)
             + cells("confounding", csv_rows("bench_confounding.csv"), confounding)
             + cells("fit_heritability", csv_rows("bench_fit_heritability.csv"),
                     heritability))
    return total


def check_integrated_panel():
    rows = [row for row in csv_rows("bench_ltfhpp_personalization.csv")
            if row["row_type"] == "replicate" and row["panel"] == "main_ablation"]
    labels = {
        "case/control": "case/control",
        "ADuLT (no family history)": "ADuLT (full personalised proband CIP, no FH)",
        "LT-FH (single K)": "LT-FH single-K",
        "FH + age CIP": "FH + age CIP (ablation)",
        "FH + age + sex CIP": "FH + age + sex CIP (ablation)",
        "FH + age + cohort CIP": "FH + age + cohort CIP (ablation)",
        "LT-FH++ (full CIP)": "LT-FH++ (full age + sex + cohort CIP)",
    }
    keys = ("corr_g_adjusted", "calibration_slope_adjusted", "effN_vs_cc_adjusted",
            "lambda_strat_raw", "lambda_strat_adjusted")
    table = ROOT / "paper/tables/integrated_panel.tex"
    for phenotype, label in labels.items():
        group = [row for row in rows if row["phenotype"] == phenotype]
        corr, slope, ncp, raw, adjusted = (
            f"{mean:.3f} $\\pm$ {se:.3f}"
            for mean, se in (mean_se(group, key) for key in keys)
        )
        require(table, f"{label} & {corr} & {slope} & {ncp}$\\times$ & "
                f"{raw} $\\to$ {adjusted}")

    checked = [row for row in rows if int(row["gibbs_n_used"])]
    if any(int(row[key]) for key in ("gibbs_nonfinite_n", "gibbs_unconverged_n")
           for row in checked):
        raise AssertionError("Integrated benchmark Gibbs cross-checks did not all converge")
    agreement = statistics.fmean(float(row["gibbs_agreement"]) for row in checked)
    mcse = max(float(row["gibbs_mcse_max"]) for row in checked)
    nrmse, slope, diff = (statistics.fmean(float(row[key]) for row in checked)
                          for key in ("gibbs_nrmse_score_sd", "gibbs_vs_pa_slope",
                                      "gibbs_minus_pa_mean"))
    require(RESULTS, f"mean PA/Gibbs agreement {agreement:.5f}",
            f"PA/Gibbs agreement is {agreement:.6f}", f"maximum MCSE {mcse:.4f}",
            f"normalized RMSE is {nrmse:.4f} score SD", f"is {slope:.3f},",
            f"Gibbs-minus-PA difference is {diff:+.4f}")
    return 4 * len(labels)


def check_paired_analysis():
    """Recompute Tables 1.2 and 32.2 from the historical paired summaries."""
    import numpy as np
    from scipy.stats import chi2

    data = json.loads(read(ROOT / "benchmarks/paired_analysis_20261214.json"))
    for name, digest in data["sha256"].items():
        assert hashlib.sha256((ROOT / "benchmarks" / name).read_bytes()).hexdigest() == digest

    spread = csv_rows("bench_accuracy_gibbsspread_20261206.csv")
    for name, pairs in data["accuracy"]["pairs"].items():
        row = one(spread, structure=name)
        n = len(pairs)
        assert n == int(row["reps"])
        for key, values in zip(data["accuracy"]["columns"], np.array(pairs).T):
            np.testing.assert_allclose([values.mean(), values.std(ddof=1)/math.sqrt(n)],
                                       [float(row[key]), float(row["se_"+key])], atol=1e-13, rtol=0)
        x, y = 1 - np.array(pairs).T
        ratio = x.mean()/y.mean()
        se = (x - ratio*y).std(ddof=1)/(math.sqrt(n)*y.mean())
        require(RESULTS, f"| {ratio:.4f} ± {se:.4f} |")

    recovery = data["recovery"]
    sizes = recovery["n_fam"]
    counts = ", ".join(f"{n:,}" for n in recovery["n_finite_se"][:-1])
    assert f"{counts} and {recovery['n_finite_se'][-1]:,}" in " ".join(read(RESULTS).split())
    rows = csv_rows("bench_pairwise_recovery.csv")
    X = np.column_stack((np.ones(len(sizes)), 1/np.array(sizes)))
    for comp, cov in recovery["covariance_of_mean_bias"].items():
        ordered = [one(rows, comp=comp, n_fam=n) for n in sizes]
        bias = np.array([float(r["bias"]) for r in ordered])
        np.testing.assert_allclose(np.sqrt(np.diag(cov)), [float(r["se_bias"]) for r in ordered])
        # Whiten the size-specific biases and design by the same factor.
        L = np.linalg.cholesky(cov)
        design, y = np.linalg.solve(L, X), np.linalg.solve(L, bias)
        b = np.linalg.lstsq(design, y, rcond=None)[0]
        half = 1.96*np.sqrt(np.diag(np.linalg.inv(design.T @ design)))
        p = chi2.sf(np.sum((y - design@b)**2), len(sizes)-2)
        cells = [f"{v:+.{d}f} [{v-h:+.{d}f}, {v+h:+.{d}f}]"
                 for v, h, d in zip(b, half, (5, 2))]
        require(RESULTS, f"| {comp} | {cells[0]} | {cells[1]} | {p:.3f} |")


def check_pairwise_recovery():
    rows = csv_rows("bench_pairwise_recovery.csv")
    for a in (row for row in rows if row["comp"] == "A"):
        n = a["n_fam"]
        c, m = (one(rows, comp=comp, n_fam=n) for comp in ("C", "M"))
        bias = " | ".join(f"{float(row['bias']):+.4f}" for row in (a, c, m))
        pinned = f"{100 * float(m['pinned_frac']):.1f}%"
        require(RESULTS, f"| {int(n):,} | {int(a['reps']):,} | {bias} | "
                f"{float(a['se_over_sd']):.2f} | {float(a['coverage']):.3f} | {pinned} |")
        if n == "1500":
            require(RESULTS, f"pinned at zero in {pinned} of replicates")


def check_personalised_resources():
    rows = csv_rows("bench_personalised_compare.csv")
    labels = {
        "ltfhplus_gibbs": "LTFHPlus Gibbs", "ltpred_gibbs": "ltpred Gibbs",
        "ltfgrs_pa_mixture": "LTFGRS PA mixture", "ltpred_pa_mixture": "ltpred PA mixture",
        "ltpred_pa": "ltpred PA",
    }
    for estimator, label in labels.items():
        group = [row for row in rows if row["estimator"] == estimator]
        mean = statistics.fmean(float(row["ms_per_family"]) for row in group)
        rss = statistics.fmean(float(row["peak_rss_bytes"]) for row in group) / 2**20
        require(RESULTS, f"| {label} | {mean:.3f} | {rss:.1f} |")


def check_review_tables():
    """Recompute Tables 5.2 and 38.1 and the values shared by the reports."""
    data = ROOT / "report" / "evidence"
    macros = ROOT / "report" / "tables" / "overview_numbers.tex"
    cohorts = json.loads(read(data / "fixed_cohort.json"))["cohorts"]
    assert [row["prev"] for row in cohorts] == [.01, .10]
    for row in cohorts:
        estimates, errors = row["estimate"], row["reported_se"]
        assert len(estimates) == len(errors) == len(set(row["fit_seed"])) == 25
        mean, sd = statistics.fmean(estimates), statistics.stdev(estimates)
        rms = math.sqrt(statistics.fmean(x*x for x in errors))
        pw, se = row["pairwise_A"], row["pairwise_se"]
        require(RESULTS, f"| {row['prev']:.2f} | {mean:.3f} | {sd:.4f} | "
                f"{rms:.4f} | {sd/rms:.2f} | {pw:.3f} ({se:.3f}) |")
        if row["prev"] == .01:
            for name, value in (("mean", f"{mean:.3f}"), ("sd", f"{sd:.4f}"),
                                ("rms", f"{rms:.4f}"), ("pw", f"{pw:.3f}"), ("pwse", f"{se:.3f}")):
                require(macros, rf"\newcommand{{\Nhe{name}}}{{{value}}}")

    probes = json.loads(read(data / "review_timings.json"))["measurements"]
    table = read(RESULTS).split("**Table 38.1.", 1)[1].split("\n\n**Repeated pins.", 1)[0]
    rows = [line for line in table.splitlines() if re.search(r"\| \d+ \|", line)]
    keys = ("pa_shared", "pa_plain", "pa_sparse", "register_4", "register_5",
            "register_6", "fit_pairwise", "fit_pairwise_multi", "gibbs_ordinary")
    assert len(rows) == len(keys)
    for key, line in zip(keys, rows):
        x = probes[key]
        assert len(x["base"]) == len(x["repeat"]) == len(x["revised"])
        use_both = key.startswith(("fit_", "gibbs_"))
        ratios = [((a+b)/2 if use_both else a)/c
                  for a, b, c in zip(x["base"], x["repeat"], x["revised"])]
        lo, mid, hi = statistics.quantiles(ratios, method="inclusive")
        assert line.endswith(f"| {len(ratios)} | {mid:.2f} [{lo:.2f}, {hi:.2f}] |"), key
        if key in ("pa_shared", "register_6"):
            name = "pinreuse" if key == "pa_shared" else "deepreg"
            for suffix, value in (("lo", lo), ("", mid), ("hi", hi)):
                require(macros, rf"\newcommand{{\N{name}{suffix}}}{{{value:.2f}}}")


def report_inputs():
    inputs = [REPORT_TEX]
    for raw in re.findall(r"\\input\{([^}]+)\}", read(REPORT_TEX)):
        inputs.append((REPORT_TEX.parent / raw).resolve())
    return inputs


def git_dirty(path):
    relative = str(path.relative_to(ROOT))
    result = subprocess.run(
        ["git", "status", "--porcelain", "--", relative], cwd=ROOT,
        check=True, capture_output=True, text=True,
    )
    return bool(result.stdout.strip())


def last_commit(path):
    result = subprocess.run(
        ["git", "rev-list", "-1", "HEAD", "--", str(path.relative_to(ROOT))],
        cwd=ROOT, check=True, capture_output=True, text=True,
    )
    return result.stdout.strip()


def check_report(version, release_date, scaling, r_lock, pgs, pa_robust, time_memory):
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise AssertionError("pypdf>=4 is required to check the tracked report") from exc

    text = "\n".join(page.extract_text() or "" for page in PdfReader(REPORT_PDF).pages)
    # TeX math spacing is sometimes extracted as ``1. 751`` rather than
    # ``1.751``; normalise only whitespace inside numeric decimals.
    text = re.sub(r"(?<=\d)\.\s+(?=\d)", ".", text)
    expected_date = f"{release_date.day} {release_date.strftime('%B %Y')}"
    _, speed_lo, speed_hi = scaling
    patterns = [
        rf"v{re.escape(version)}", re.escape(expected_date),
        rf"{speed_lo:.0f}\s*[–-]\s*{speed_hi:.0f}",
        re.escape(f"{r_lock['gibbs']:.2f}"), re.escape(f"{r_lock['pa']:.0f}"),
        re.escape(f"{r_lock['gibbs_one']:.3f}"),
        re.escape(f"{r_lock['pa_one']:.0f}"),
        re.escape(f"{pgs['joint']:.3f}"), re.escape(f"{pgs['pgs']:.3f}"),
        re.escape(f"{pgs['fh']:.3f}"),
        re.escape(pa_robust[0]), re.escape(pa_robust[1]),
    ]
    for pattern in patterns:
        if not re.search(pattern, text):
            raise AssertionError(f"tracked PDF is missing /{pattern}/; rebuild it")
    compact = re.sub(r"\s+", "", text)
    for row in time_memory:
        if re.sub(r"\s+", "", row) not in compact:
            raise AssertionError(f"tracked PDF is missing time/memory row {row!r}; rebuild it")

    if not (ROOT / ".git").exists() or git_dirty(REPORT_PDF):
        return
    pdf_commit = last_commit(REPORT_PDF)
    for source in report_inputs():
        if git_dirty(source):
            raise AssertionError(f"{source.relative_to(ROOT)} changed without rebuilding the PDF")
        source_commit = last_commit(source)
        if not source_commit:
            continue
        current = subprocess.run(
            ["git", "merge-base", "--is-ancestor", source_commit, pdf_commit],
            cwd=ROOT, check=False,
        )
        if current.returncode:
            raise AssertionError(
                f"tracked PDF predates {source.relative_to(ROOT)}; rebuild it"
            )


def version_and_date():
    init = read(ROOT / "ltpred/__init__.py")
    version_match = re.search(r'^__version__\s*=\s*["\']([^"\']+)', init, re.M)
    cff = read(ROOT / "CITATION.cff")
    date_match = re.search(r"^date-released:\s*[\"']?([0-9-]+)", cff, re.M)
    if not version_match or not date_match:
        raise AssertionError("could not read release version/date")
    version = version_match.group(1)
    release_date = date.fromisoformat(date_match.group(1))
    require(ROOT / "CITATION.cff", f"version: {version}")
    expected_date = f"{release_date.day} {release_date.strftime('%B %Y')}"
    require(REPORT_TEX, f"v{version}", expected_date)
    return version, release_date


def check_time_memory_rerun():
    """Keep the v0.6.1 measurements tied to their sources and published rows."""
    capsule = ROOT / "benchmarks/results/2026-09-09-time-memory-v061-rerun"
    artifact = json.loads(read(capsule / "results.json"))
    provenance = json.loads(read(capsule / "provenance.json"))
    assert hashlib.sha256((capsule / "results.json").read_bytes()).hexdigest() == provenance["results_sha256"]
    assert artifact["baseline_revision"] == provenance["baseline_revision"] == "52dec5294c101d4730c86d3307091be75dc47a5e"
    assert provenance["candidate_revision"] == provenance["candidate_revision_after"] == "b516271266a9fa0d95f5137954e4a284d1913ccb"
    assert provenance["source_stable"] and provenance["exit_code"] == 0
    assert provenance["source_status_before"] == provenance["source_status_after"] == ""
    assert provenance["source_hashes_before"] == provenance["source_hashes_after"]
    assert all(provenance["source_hashes_before"][path] == digest
               for path, digest in artifact["source_hashes"]["candidate"].items())
    assert artifact["benchmark_sha256"] == provenance["source_hashes_before"]["benchmarks/bench_time_memory.py"]
    assert artifact["power_guard"]["status"] == "passed"
    assert len(artifact["thread_variables"]) == 6 and set(artifact["thread_variables"].values()) == {"1"}
    labels = {
        "graph_200k": "Parent graph, 200,000 records",
        "graph_1m": "Parent graph, 1,000,000 records",
        "pa_mixed": "PA, mixed pin masks",
        "pa_pin": "PA, common pin mask",
        "pa_intervals": "PA, intervals only",
        "pa_mixture": "PA, censoring mixture",
        "pipeline": "Register scoring, 300 probands",
    }
    rows = {(row["case"], row["arm"], row["mode"]): row for row in artifact["results"]}
    expected = {(case, arm, mode) for case in labels
                for arm in ("baseline", "candidate") for mode in ("time", "allocation")}
    assert len(artifact["results"]) == 28 and set(rows) == expected
    assert set(artifact["agreement"]) == set(labels)
    report_rows = []
    for case, label in labels.items():
        for arm, version in (("baseline", "0.6.0"), ("candidate", "0.6.1")):
            for mode in ("time", "allocation"):
                row = rows[case, arm, mode]
                assert row["source_hashes"] == artifact["source_hashes"][arm]
                assert row["settings"] == rows[case, "baseline", "time"]["settings"]
                assert row["environment"]["ltpred"] == version
                assert row["environment"]["numba_threads"] == 1
                for key in ("python", "numpy", "scipy", "numba"):
                    assert row["environment"][key] == artifact["results"][0]["environment"][key]
                values = [row["peak_allocated_bytes"]] if mode == "allocation" else [
                    row["peak_rss_bytes"], row["first_call_seconds"], *row["warm_seconds"]]
                assert all(math.isfinite(value) and value > 0 for value in values)
                if mode == "time":
                    assert len(row["warm_seconds"]) == 5
        if case.startswith("graph_"):
            assert artifact["agreement"][case] == {"identical_graph": True}
            assert rows[case, "baseline", "allocation"]["graph_sha256"] == rows[case, "candidate", "allocation"]["graph_sha256"]
        else:
            fields = ("est", "var") if case.startswith("pa_") else (
                "est", "var", "n_relatives", "n_conditioned", "n_closure_only", "degree_max")
            assert artifact["agreement"][case] == dict.fromkeys(fields, 0.0)
        times = [rows[case, arm, "time"] for arm in ("baseline", "candidate")]
        medians = [statistics.median(row["warm_seconds"]) for row in times]
        first = " / ".join(f"{row['first_call_seconds']:.3f}" for row in times)
        warm = " / ".join(f"{value:.3f}" for value in medians)
        speed = f"{medians[0] / medians[1]:.2f}"
        rss = " / ".join(f"{row['peak_rss_bytes'] / 2**20:.1f}" for row in times)
        alloc = " / ".join(f"{rows[case, arm, 'allocation']['peak_allocated_bytes'] / 2**20:.1f}"
                           for arm in ("baseline", "candidate"))
        require(capsule / "README.md", f"| {label} | {first} | {warm} | {speed}x |",
                f"| {label} | {rss} | {alloc} |")
        require(RESULTS, f"| {label} | {warm} | {speed}× | {rss} | {alloc} |")
        require(ROOT / "report/efficient_inference.tex",
                f"{label} & {warm} & ${speed}\\times$ & {rss}")
        report_rows.append(f"{label} {warm} {speed}× {rss}")
    return report_rows


def main():
    for name in ("bench_gwas_power_10reps_20261206.csv", "bench_personalised_compare_ltfgrs120_20261206.csv"):
        require(RESULTS, name, hashlib.sha256((ROOT / "benchmarks" / name).read_bytes()).hexdigest())
    version, release_date = version_and_date()
    run_links = check_run_index()
    scaling = check_scaling()
    scaling_prose = check_scaling_prose()
    capsules = check_capsule_integrity() + list(check_joint_pairwise_capsules())
    pa_robust = check_pa_robustness()
    cc, en, n_fam = check_ipw()
    check_register_and_warmup()
    r_lock = check_r_lock()
    pgs = check_pgs()
    table_cells = check_paper_tables() + check_integrated_panel()
    check_paired_analysis()
    check_pairwise_recovery()
    check_personalised_resources()
    check_review_tables()
    time_memory = check_time_memory_rerun()
    check_report(version, release_date, scaling, r_lock, pgs, pa_robust, time_memory)
    print(
        f"Evidence artifacts internally consistent: scaling {scaling[0]}; "
        f"PA stress floor {pa_robust[0]} (worst {pa_robust[1]}); "
        f"IPW {cc}/{en} (N={n_fam:,}); "
        f"R locks {r_lock['details']['gibbs']} and {r_lock['details']['pa']}; "
        f"PGS {pgs['headline']}; {table_cells} paper-table cells; "
        f"time/memory {len(time_memory)} matched cases; array-API prose "
        f"{scaling_prose}; {len(capsules)} integrity-checked capsules; "
        f"{run_links} CSV run references; PDF v{version}."
    )


if __name__ == "__main__":
    try:
        main()
    except (AssertionError, OSError, subprocess.SubprocessError) as exc:
        print(f"evidence check failed: {exc}", file=sys.stderr)
        raise SystemExit(1)
