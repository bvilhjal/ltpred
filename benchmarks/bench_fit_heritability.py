"""Measure heritability-fit bias and across-dataset variability.

Independent cohorts measure recovery and across-cohort SD. The separate
`--fixed-cohort` panel varies only the fitter seed to check Monte Carlo
error at K=.01, h2=.2 and the public schedule. Use `--prev .1` for a
commoner trait. Each mode writes its own CSV.
"""

import os
import time
import argparse

import numpy as np

from _common import write_rows
from ltpred import simulate_under_LTM_single, fit_heritability

HERE = os.path.dirname(os.path.abspath(__file__))

STRUCTURES = {
    "parents": ["m", "f"],
    "parents+2 sibs": ["m", "f", "s1", "s2"],
    "extended": ["m", "f", "s1", "s2", "mgm", "mgf", "pgm", "pgf"],
}


def fit_replicates(fam_vec, h2_true, n_fam, prev, reps, seed0, n_iter, burn_in,
                   inner_sweeps):
    """Fit `reps` independent simulated cohorts; return (fitted[], reported_se[])."""
    fitted = np.empty(reps)
    rep_se = np.empty(reps)
    for r in range(reps):
        sim = simulate_under_LTM_single(fam_vec=fam_vec, h2=h2_true, n_sim=n_fam,
                                        pop_prev=prev, seed=seed0 + r)
        res = fit_heritability(sim.families, sampling="population",
                               n_iter=n_iter, burn_in=burn_in,
                               inner_sweeps=inner_sweeps,
                               seed=seed0 + 100_000 + r)
        fitted[r] = res.h2
        rep_se[r] = res.h2_se
    return fitted, rep_se


def fixed_cohort(args):
    """Compare repeat-seed SD to RMS batch SE on exactly the same families."""
    rows = []
    for h2 in args.h2:
        sim = simulate_under_LTM_single(
            fam_vec=STRUCTURES["parents+2 sibs"], h2=h2, n_sim=args.n_fam,
            pop_prev=args.prev, seed=args.seed)
        fits = []
        for r in range(args.reps):
            seed = args.seed + 100_000 + r
            fit = fit_heritability(sim.families, sampling="population", seed=seed,
                                   n_iter=args.n_iter, burn_in=args.burn_in,
                                   inner_sweeps=args.inner_sweeps)
            fits.append((fit.h2, fit.h2_se))
            rows.append(dict(h2=h2, prev=args.prev, n_fam=args.n_fam,
                             data_seed=args.seed, fit_seed=seed, n_iter=args.n_iter,
                             burn_in=args.burn_in, inner_sweeps=args.inner_sweeps,
                             estimate=fit.h2, reported_se=fit.h2_se))
        est, se = np.asarray(fits).T
        print(f"K={args.prev:g} h2={h2:g} repeat-seed SD={est.std(ddof=1):.5f} "
              f"RMS reported MC SE={np.sqrt(np.mean(se**2)):.5f}")
    path = write_rows(os.path.join(HERE, "bench_fit_heritability_fixed.csv"), rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-cohort", action="store_true",
                    help="only repeat the fit on one cohort (defaults K=.01, h2=.2, 1500/500)")
    ap.add_argument("--h2", type=float, nargs="+")
    ap.add_argument("--n-fam", type=int, default=3000)
    ap.add_argument("--sizes", type=int, nargs="+", default=[1000, 2000, 4000, 8000])
    ap.add_argument("--prev", type=float)
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--reps-scaling", type=int, default=15)
    ap.add_argument("--n-iter", type=int)
    ap.add_argument("--burn-in", type=int)
    ap.add_argument("--inner-sweeps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=100)
    args = ap.parse_args()
    if args.h2 is None:
        args.h2 = [0.2] if args.fixed_cohort else [0.2, 0.4, 0.6, 0.8]
    if args.prev is None:
        args.prev = .01 if args.fixed_cohort else .1
    if args.n_iter is None:
        args.n_iter = 1500 if args.fixed_cohort else 500
    if args.burn_in is None:
        args.burn_in = 500 if args.fixed_cohort else 150
    if args.fixed_cohort:
        if args.reps < 2:
            ap.error("--fixed-cohort needs at least two fitter seeds")
        return fixed_cohort(args)

    fam_a = STRUCTURES["parents+2 sibs"]
    simulate_under_LTM_single(fam_vec=fam_a, h2=0.5, n_sim=50, pop_prev=args.prev, seed=0)
    fit_heritability(simulate_under_LTM_single(fam_vec=fam_a, h2=0.5, n_sim=50,
                     pop_prev=args.prev, seed=0).families, sampling="population",
                     n_iter=20, burn_in=5)  # warm JIT

    rows = []

    # (a) bias & precision vs true h2  ------------------------------------------
    print("== (a) bias & precision vs true h2 (n_fam=%d, %s) ==" % (args.n_fam, "parents+2 sibs"))
    for h2 in args.h2:
        t0 = time.time()
        fitted, rep_se = fit_replicates(fam_a, h2, args.n_fam, args.prev, args.reps,
                                        args.seed, args.n_iter, args.burn_in, args.inner_sweeps)
        bias = float(fitted.mean() - h2)
        sd = float(fitted.std(ddof=1))
        se_rep = float(np.median(rep_se))
        rows.append(dict(panel="bias_precision", h2=h2, n_fam=args.n_fam,
                         structure="parents+2 sibs", bias=bias, sd=sd,
                         reported_se=se_rep, reps=args.reps))
        print(f"  h2={h2:.1f} | fitted={fitted.mean():.3f}  bias={bias:+.3f}  "
              f"SD={sd:.3f} | reported se={se_rep:.4f}  (SD/se={sd/se_rep:.0f}x)  "
              f"[{time.time()-t0:.0f}s]")

    # (b) precision vs #families (and structure)  -------------------------------
    print("== (b) precision (SD) vs #families (h2=0.5) ==")
    for n in args.sizes:
        fitted, _ = fit_replicates(fam_a, 0.5, n, args.prev, args.reps_scaling,
                                   args.seed + 1000, args.n_iter, args.burn_in, args.inner_sweeps)
        sd = float(fitted.std(ddof=1))
        rows.append(dict(panel="scaling", h2=0.5, n_fam=n, structure="parents+2 sibs",
                         bias=float(fitted.mean() - 0.5), sd=sd, reported_se=np.nan,
                         reps=args.reps_scaling))
        print(f"  n_fam={n:5d} | SD={sd:.3f}")
    print("== structure at n_fam=%d, h2=0.5 ==" % args.n_fam)
    for name, fv in STRUCTURES.items():
        fitted, _ = fit_replicates(fv, 0.5, args.n_fam, args.prev, args.reps_scaling,
                                   args.seed + 2000, args.n_iter, args.burn_in, args.inner_sweeps)
        sd = float(fitted.std(ddof=1))
        rows.append(dict(panel="structure", h2=0.5, n_fam=args.n_fam, structure=name,
                         bias=float(fitted.mean() - 0.5), sd=sd, reported_se=np.nan,
                         reps=args.reps_scaling))
        print(f"  {name:16s} ({len(fv)} rel) | SD={sd:.3f}")

    write_csv(rows)
    print("\nwrote bench_fit_heritability.csv")


def write_csv(rows):
    fields = ["panel", "h2", "n_fam", "structure", "bias", "sd", "reported_se", "reps"]
    return write_rows(os.path.join(HERE, "bench_fit_heritability.csv"), rows, fields)


if __name__ == "__main__":
    main()
