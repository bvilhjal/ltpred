#!/usr/bin/env Rscript
# Locked LTFHPlus Gibbs pass on a threshold table written by
# bench_ltfhplus_compare.py. Not a standalone simulator: Python owns the
# families so both packages see identical C_F.

args <- commandArgs(trailingOnly = TRUE)
if (length(args) < 6) {
  stop("usage: ltfhplus_compare.R IN.csv OUT.csv h2 tol workers seed")
}
in_csv <- args[[1]]
out_csv <- args[[2]]
h2 <- as.numeric(args[[3]])
tol <- as.numeric(args[[4]])
workers <- as.integer(args[[5]])
seed <- as.integer(args[[6]])
if (is.na(seed)) {
  stop("seed must be an integer accepted by set.seed")
}

if (!requireNamespace("LTFHPlus", quietly = TRUE)) {
  stop("LTFHPlus is not installed. From R: ",
       "install.packages('LTFHPlus') or remotes::install_github('EmilMiP/LTFHPlus')")
}
suppressPackageStartupMessages({
  library(LTFHPlus)
  library(future)
})

if (workers <= 1L) {
  plan(sequential)
} else {
  plan(multisession, workers = workers)
}
on.exit(plan(sequential), add = TRUE)

tbl <- read.csv(in_csv, stringsAsFactors = FALSE)
# R reads "Inf"/"-Inf"; keep them numeric.
tbl$lower <- as.numeric(tbl$lower)
tbl$upper <- as.numeric(tbl$upper)

# Same time contract as the Python arms (bench_ltfhplus_compare.py worker_main):
# warm up on the *full* family set, then time an identical second call, and
# record the warm-up (first-call) time separately. A small warm-up subset is not
# enough for a microsecond-scale estimator: ltpred's PA switches from the serial
# to the parallel kernel at 128 families, so an 8-family warm-up leaves the
# kernel the timed call actually uses uncompiled and charges its load to the
# measurement. Warming every arm at full size keeps the contract identical
# across arms and makes the first-call cost visible instead of hidden.
set.seed(seed)
t_warm <- proc.time()[["elapsed"]]
invisible(estimate_liability(
  .tbl = tbl,
  h2 = h2,
  pid = "indiv_ID",
  fam_id = "fam_ID",
  role = "role",
  out = c("genetic"),
  tol = tol
))
seconds_warmup <- proc.time()[["elapsed"]] - t_warm

set.seed(seed)
t0 <- proc.time()[["elapsed"]]
est <- estimate_liability(
  .tbl = tbl,
  h2 = h2,
  pid = "indiv_ID",
  fam_id = "fam_ID",
  role = "role",
  out = c("genetic"),
  tol = tol
)
elapsed <- proc.time()[["elapsed"]] - t0

out <- data.frame(
  fam_ID = est$fam_ID,
  genetic_est = est$genetic_est,
  genetic_se = est$genetic_se,
  seconds = elapsed,
  seconds_warmup_full = seconds_warmup,
  workers = future::nbrOfWorkers(),
  seed = seed,
  r_version = R.version.string,
  rng_kind = paste(RNGkind(), collapse = "/"),
  ltfhplus_version = as.character(utils::packageVersion("LTFHPlus")),
  stringsAsFactors = FALSE
)
write.csv(out, out_csv, row.names = FALSE)
cat(sprintf("LTFHPlus %s  workers=%s  seed=%d  families=%d  seconds=%.3f  warmup=%.3f\n",
            out$ltfhplus_version[1], out$workers[1], seed, nrow(out), elapsed,
            seconds_warmup))
