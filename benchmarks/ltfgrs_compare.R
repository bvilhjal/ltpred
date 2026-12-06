#!/usr/bin/env Rscript
# Locked LTFGRS pass on a threshold table written by
# bench_ltfhplus_compare.py. LTFHPlus 2.2.0 has no PA path; LTFGRS is the
# public PA package from the same authors (default method = "PA", useMixture =
# FALSE; both settable by argument). Since LTFGRS 1.2.0 the package also
# implements method = "Gibbs" (LT-FH++), so this helper serves both arms; the
# Gibbs arm is stochastic and must be given a seed (8th argument).

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 5) {
  stop("usage: ltfgrs_compare.R IN.csv OUT.csv h2 tol workers [method] [use_mixture] [seed]")
}
in_csv <- args[[1]]
out_csv <- args[[2]]
h2 <- as.numeric(args[[3]])
tol <- as.numeric(args[[4]])
workers <- as.integer(args[[5]])
method <- if (length(args) >= 6L) args[[6]] else "PA"
use_mixture <- if (length(args) >= 7L) toupper(args[[7]]) == "TRUE" else FALSE
# PA is deterministic and needs no seed. LTFGRS's Gibbs arm (method = "Gibbs",
# available since 1.2.0) is stochastic, so it must be seeded to be reproducible;
# pass the seed as the 8th argument and it is recorded in the output.
seed <- if (length(args) >= 8L) as.integer(args[[8]]) else NA_integer_
if (method == "Gibbs" && is.na(seed)) {
  stop("method = \"Gibbs\" requires a seed argument (8th) for reproducibility")
}

if (!requireNamespace("LTFGRS", quietly = TRUE)) {
  stop("LTFGRS is not installed. From R: install.packages('LTFGRS')")
}
suppressPackageStartupMessages({
  library(LTFGRS)
  library(future)
})

if (workers <= 1L) {
  plan(sequential)
} else {
  plan(multisession, workers = workers)
}
on.exit(plan(sequential), add = TRUE)

tbl <- read.csv(in_csv, stringsAsFactors = FALSE)
tbl$lower <- as.numeric(tbl$lower)
tbl$upper <- as.numeric(tbl$upper)

# Same time contract as the Python arms and ltfhplus_compare.R: warm up on the
# *full* family set, then time an identical second call. The warm-up (first
# call) is recorded separately in seconds_warmup_full.
t_warm <- proc.time()[["elapsed"]]
if (!is.na(seed)) set.seed(seed)
invisible(estimate_liability(
  .tbl = tbl,
  h2 = h2,
  pid = "indiv_ID",
  fid = "fam_ID",
  role = "role",
  out = c("genetic"),
  tol = tol,
  method = method,
  useMixture = use_mixture
))
seconds_warmup <- proc.time()[["elapsed"]] - t_warm

t0 <- proc.time()[["elapsed"]]
if (!is.na(seed)) set.seed(seed)
est <- estimate_liability(
  .tbl = tbl,
  h2 = h2,
  pid = "indiv_ID",
  fid = "fam_ID",
  role = "role",
  out = c("genetic"),
  tol = tol,
  method = method,
  useMixture = use_mixture
)
elapsed <- proc.time()[["elapsed"]] - t0

# LTFGRS PA returns est / var, so its genetic_se column is the posterior SD
# sqrt(var), not a Monte-Carlo SE; Gibbs may use genetic_est / genetic_se.
if ("est" %in% names(est)) {
  genetic_est <- est$est
  genetic_se <- if ("var" %in% names(est)) sqrt(pmax(est$var, 0)) else NA_real_
} else {
  genetic_est <- est$genetic_est
  genetic_se <- est$genetic_se
}

out <- data.frame(
  fam_ID = est[[1]],
  genetic_est = genetic_est,
  genetic_se = genetic_se,
  seconds = elapsed,
  seconds_warmup_full = seconds_warmup,
  workers = future::nbrOfWorkers(),
  ltfgrs_version = as.character(utils::packageVersion("LTFGRS")),
  method = method,
  use_mixture = use_mixture,
  seed = if (is.na(seed)) NA_integer_ else seed,
  # LTFGRS hardcodes the Gibbs budget upstream (estimate_liability_single()
  # passes burn_in = 1000; Gibbs_estimator() calls rtmvnorm.gibbs(n_sim = 1e5)
  # and repeats whole rounds until the batch-means SE is below tol). Recorded
  # here so the artifact states the budget the arm actually ran with; re-check
  # both against the package source whenever ltfgrs_version changes.
  gibbs_burn_in = if (method == "Gibbs") 1000L else NA_integer_,
  gibbs_n_sim_per_round = if (method == "Gibbs") 100000L else NA_integer_,
  stringsAsFactors = FALSE
)
write.csv(out, out_csv, row.names = FALSE)
cat(sprintf("LTFGRS %s  method=%s useMixture=%s workers=%s families=%d seconds=%.4f  warmup=%.4f  seed=%s\n",
            out$ltfgrs_version[1], method, use_mixture, out$workers[1],
            nrow(out), elapsed, seconds_warmup,
            if (is.na(seed)) "none" else as.character(seed)))
