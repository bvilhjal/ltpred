"""Run the end-to-end demonstration behind report/ltpred_overview.tex.

An independent historical cohort supplies the incidence curve for a simulated
register. The example then constructs GWAS phenotypes and age-40 family-history
scores, fits h2 on separate families, and compares three inference engines.

Writes report/evidence/overview_demo.json (timings, accuracy, provenance and a
fixed subsample for the scatter plots). Needs ltpred[fast,sim]. Run with the
thread pins below so timings are comparable:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    NUMBA_NUM_THREADS=4 PYTHONPATH=. python report/overview_demo.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import resource
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

T_START = time.perf_counter()
import numpy as np  # noqa: E402
import ltpred  # noqa: E402
T_IMPORT = time.perf_counter() - T_START

from ltpred import (estimate_liabilities, estimate_liability,  # noqa: E402
                    fit_heritability, kaplan_meier_cip, simulate_pedigree,
                    simulate_followup_records, simulate_register_liabilities,
                    simulate_under_LTM_single)

OUT = Path(__file__).resolve().parent / "evidence" / "overview_demo.json"
SEED = 20261202
H2 = 0.5
K_LIFE, MID, SLOPE = 0.10, 60.0, 1.0 / 8.0
EVAL_AGE, INDEX_AGE = 70.0, 40.0
AGE_GRID = np.arange(0, 121, 1.0)
TRUE_CIP = K_LIFE / (1.0 + np.exp((MID - AGE_GRID) * SLOPE))
TRUE_CIP[0] = 0.0                      # zero-incidence anchor: onsets invert exactly
N_FOUNDER_PAIRS = 3000
N_REFERENCE = 50_000
REFERENCE_END = 1919.0
N_FIT_FAMILIES = 3000
N_ENGINE_FAMILIES = 2000
N_SCATTER = 1500


def peak_rss_mib():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / 2**20 if sys.platform == "darwin" else rss / 1024.0


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


def auc(score, outcome):
    """Mann-Whitney rank AUC."""
    from scipy.stats import rankdata
    r = rankdata(score)
    n1 = int(outcome.sum())
    n0 = outcome.size - n1
    return float((r[outcome].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def source_provenance():
    root = Path(__file__).resolve().parents[1]
    if Path(ltpred.__file__).resolve().parent != root / "ltpred":
        raise RuntimeError("Run with PYTHONPATH=. from the LTpred checkout used for scoring")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    changes = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "ltpred", "pyproject.toml"], cwd=root, text=True)
    return {"git_commit": commit, "package_sources_dirty": bool(changes.strip()),
            "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-overview-demo")
    source = source_provenance()
    rng = np.random.default_rng(SEED)
    res = {"stages": {}}

    # 0. a register: parent pointers, diagnoses, ages, birth years
    descendants = 3
    (ids, father, mother), t_ped = timed(lambda: simulate_pedigree(
        rng, n_founder_pairs=N_FOUNDER_PAIRS, gens=descendants))
    cohort, t_liab = timed(lambda: simulate_register_liabilities(
        rng, ids, father, mother, h2=H2, cip_ages=AGE_GRID, cip_values=TRUE_CIP,
        eval_age=EVAL_AGE, method="mendelian"))
    n = len(ids)
    res["register"] = {"people": n, "cases": int(cohort.status.sum()),
                       "generations": 1 + descendants, "founder_pairs": N_FOUNDER_PAIRS,
                       "h2": H2, "lifetime_incidence_limit": K_LIFE, "followup_age": EVAL_AGE,
                       "simulation_seconds": t_ped + t_liab}

    # 1. Fit the incidence curve before any target follow-up is observed.
    assert REFERENCE_END < cohort.birth_time.min()
    reference = simulate_followup_records(
        np.random.default_rng(SEED + 2), N_REFERENCE, pop_prev=K_LIFE,
        mid_point=MID, slope=SLOPE, birth_year_range=(REFERENCE_END - 150, REFERENCE_END - 80),
        admin_end=REFERENCE_END)
    ref_exit = np.minimum(reference.age_exit, EVAL_AGE)
    ref_case = (reference.event == 1) & (reference.age_exit <= EVAL_AGE)
    km, t_cip = timed(lambda: kaplan_meier_cip(reference.age_entry, ref_exit, ref_case))
    observed_ages = AGE_GRID <= EVAL_AGE
    score_ages = AGE_GRID[observed_ages]
    cip_hat = np.r_[0.0, km.values][np.searchsorted(km.ages, score_ages, side="right")]
    k_hat = float(cip_hat[-1])
    res["stages"]["cip"] = {
        "seconds": t_cip, "reference_people": km.n_entered,
        "reference_dropped": reference.n_dropped, "reference_end": REFERENCE_END,
        "k_at_70_est": k_hat, "k_at_70_true": float(TRUE_CIP[observed_ages][-1]),
        "max_abs_error_to_70": float(np.max(np.abs(cip_hat - TRUE_CIP[observed_ages])))}

    common = dict(ids=cohort.ids, father=cohort.father, mother=cohort.mother,
                  status=cohort.status.astype(int), age=cohort.age,
                  cip_ages=score_ages, cip_values=cip_hat, k_pop=k_hat, h2=H2)

    # 2. GWAS phenotype: own diagnosis in, relatives to third degree
    estimate_liabilities(probands=cohort.ids[:64], use="gwas", **common)
    gw, t_gw = timed(lambda: estimate_liabilities(probands=cohort.ids, use="gwas", **common))
    est = np.asarray(gw.est)
    g = cohort.genetic
    r_case = float(np.corrcoef(cohort.status, g)[0, 1])
    res["stages"]["gwas_scores"] = {
        "seconds": t_gw, "probands": n, "per_second": n / t_gw,
        "corr_truth": float(np.corrcoef(est, g)[0, 1]),
        "corr_case_status_truth": r_case,
        "median_relatives": float(np.median(gw.n_relatives)),
        "slope_truth_on_score": float(np.polyfit(est, g, 1)[0])}

    # 3. prediction at age 40: own diagnosis hidden, relatives censored at the date
    at_risk = np.where(cohort.status, cohort.age > INDEX_AGE, cohort.age >= INDEX_AGE)
    index_time = cohort.birth_time + INDEX_AGE
    pr, t_pr = timed(lambda: estimate_liabilities(
        probands=[p for p, k in zip(cohort.ids, at_risk) if k],
        use="prediction", birth_time=cohort.birth_time, index_time=index_time[at_risk],
        **common))
    pest = np.asarray(pr.est)
    future = cohort.status[at_risk]
    decile = np.searchsorted(np.quantile(pest, np.linspace(0.1, 0.9, 9)), pest, side="right")
    counts = np.bincount(decile, minlength=10)
    cases = np.bincount(decile[future], minlength=10)
    res["stages"]["prediction_scores"] = {
        "seconds": t_pr, "probands": int(at_risk.sum()), "index_age": INDEX_AGE,
        "corr_truth": float(np.corrcoef(pest, g[at_risk])[0, 1]),
        "future_cases": int(future.sum()), "auc_future": auc(pest, future),
        "decile_people": counts.tolist(), "decile_cases": cases.tolist()}

    # 4. heritability from independent nuclear families
    fit_sim = simulate_under_LTM_single(fam_vec=["m", "f", "s1", "s2"], h2=H2, pop_prev=0.10,
                                        n_sim=N_FIT_FAMILIES, use_age=False, seed=SEED)
    fit, t_fit = timed(lambda: fit_heritability(fit_sim.families, sampling="population", seed=1))
    res["stages"]["fit_h2"] = {"seconds": t_fit, "families": N_FIT_FAMILIES,
                               "h2_true": H2, "h2_est": float(fit.h2)}

    # 5. three engines on one set of families (age-dependent LT-FH++ bounds)
    eng = simulate_under_LTM_single(fam_vec=["m", "f", "s1"], h2=H2, pop_prev=0.05,
                                    n_sim=N_ENGINE_FAMILIES, use_age=True, seed=SEED + 1)
    estimate_liability(eng.families[:20], h2=H2)
    estimate_liability(eng.families[:20], h2=H2, method="gibbs", seed=1)
    pa, t_pa = timed(lambda: estimate_liability(eng.families, h2=H2))
    gb, t_gb = timed(lambda: estimate_liability(eng.families, h2=H2, method="gibbs", seed=1))
    estimate_liability(eng.families, h2=H2, method="quadrature")
    qd, t_qd = timed(lambda: estimate_liability(eng.families, h2=H2, method="quadrature"))
    qg = np.asarray(qd.genetic)
    res["engines"] = {"families": N_ENGINE_FAMILIES, "pa_seconds": t_pa, "gibbs_seconds": t_gb,
                      "quadrature_seconds": t_qd,
                      "rmse_pa_quadrature": float(np.sqrt(np.mean((np.asarray(pa.genetic) - qg)**2))),
                      "rmse_gibbs_quadrature": float(np.sqrt(np.mean((np.asarray(gb.genetic) - qg)**2))),
                      "corr_pa_gibbs": float(np.corrcoef(pa.genetic, gb.genetic)[0, 1]),
                      "rmse_pa_gibbs": float(np.sqrt(np.mean((np.asarray(pa.genetic) - np.asarray(gb.genetic))**2)))}

    # scatter subsample, fixed
    pick = np.random.default_rng(1).choice(n, size=min(N_SCATTER, n), replace=False)
    pick_eng = np.random.default_rng(2).choice(len(pa.genetic), size=min(N_SCATTER, len(pa.genetic)), replace=False)
    res["scatter"] = {
        "truth": np.round(g[pick], 4).tolist(), "score": np.round(est[pick], 4).tolist(),
        "case": cohort.status[pick].astype(int).tolist(),
        "pa": np.round(np.asarray(pa.genetic)[pick_eng], 4).tolist(),
        "gibbs": np.round(np.asarray(gb.genetic)[pick_eng], 4).tolist(),
        "quadrature": np.round(qg[pick_eng], 4).tolist(),
        "cip_age": score_ages.tolist(),
        "cip_true": np.round(TRUE_CIP[observed_ages], 5).tolist(),
        "cip_est": np.round(cip_hat, 5).tolist()}

    import numba
    import phensim
    import scipy
    res["provenance"] = {
        "run_id": run_id, **source, "ltpred": ltpred.__version__, "phensim": phensim.__version__,
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "numba": numba.__version__, "numba_threads": int(numba.get_num_threads()),
        "thread_pins": {name: os.environ.get(name) for name in
                        ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS")},
        "machine": f"{platform.system()} {platform.machine()}", "seed": SEED,
        "load_avg_1min": os.getloadavg()[0], "import_seconds": T_IMPORT,
        "peak_rss_mib": peak_rss_mib(), "total_seconds": time.perf_counter() - T_START}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({k: v for k, v in res.items() if k != "scatter"}, indent=1))


if __name__ == "__main__":
    main()
