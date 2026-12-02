# ==============================================================================
# 02_var_granger.R  --  Stationarity, VAR, Granger causality, IRFs
#
# WHAT IT DOES
#   Takes the merged quarterly series from 01_build_series.R and tests the
#   FOLLOW vs COINCIDE vs PRECEDE question linking reform discourse to policy:
#     1. Stationarity tests (ADF + KPSS) on each series; difference as needed.
#     2. VAR lag selection (AIC / BIC / HQ / FPE), capped given the short series.
#     3. Granger causality BOTH directions (discourse -> policy, policy -> discourse).
#     4. Impulse-response functions with bootstrap confidence intervals.
#     5. Robustness: lag sensitivity sweep (+ stubs for annual / local projections).
#
# INPUT
#   outputs/timeseries/quarterly_series.csv      (from 01_build_series.R)
#
# OUTPUTS
#   outputs/tables/stationarity_tests.csv
#   outputs/tables/var_lag_selection.csv
#   outputs/tables/granger_tests.csv
#   outputs/timeseries/irf_estimates.csv
#   outputs/timeseries/var_model.rds
#
# HOW TO RUN
#   Rscript code/03_timeseries/02_var_granger.R
#
# IMPORTANT CAVEAT (read README "Data caveats"):
#   ~132 nominal quarters (~129 observed) over 1987-2020, with 3 gaps. A VAR's
#   parameter count is k^2 * p; with k = 2-4 series the usable lag length p is
#   SMALL. We CAP p (P_MAX below) and report sensitivity rather than chasing a
#   long lag. If VAR diagnostics fail, prefer the local-projection alternative
#   stubbed at the bottom.
# ==============================================================================

source(here::here("code", "03_timeseries", "00_utils.R"))
suppressPackageStartupMessages({
  library(vars)
  library(tseries)
  library(urca)
  library(lmtest)
})

set.seed(20200101)  # reproducible bootstrap IRFs

# ------------------------------------------------------------------------------
# Config
# ------------------------------------------------------------------------------
# Which two (or more) series enter the VAR. Keep it to 2 for power; add subtype
# series only as separate robustness VARs.
# PRIMARY discourse series is `net_density` = mean distinct reform-anchor terms per article
# minus the retrenchment analogue (the lexical-dictionary measure). This is the SAME series
# Figure 1 plots and 04_legitimation.py regresses -- figure and inference are identical.
# It is era-flat (KIS/KJI/KJU net_density means 1.00/1.15/0.98), so the lead-lag is not a founding-era
# level artifact. Robustness alternatives: `net_reform` (the LLM classifier reform-minus-
# retrench share -- a separate, null robustness arm), one-sided "reform_density", or
# "external_opening_share" against the external_opening policy arm.
DISCOURSE_VAR <- "net_density"            # endogenous var 1 (the discourse side)
POLICY_VAR    <- "policy_reform_sum"    # reform-direction domestic events, as in every timing test (was policy_intensity_sum, which adds retrenchment)  # endogenous var 2 (the policy side; domestic_reform arm)

P_MAX     <- 4L      # max candidate VAR lag (quarters). Capped for the short series.
IRF_HORIZON <- 8L    # IRF horizon in quarters (= 2 years)
IRF_BOOT_N  <- 1000L # bootstrap replications for IRF CIs
LOGIT_SHARE <- FALSE # TODO: set TRUE to logit-transform the bounded reform share
                     #       before stationarity/differencing (see 00_utils.R).

# ------------------------------------------------------------------------------
# 0. Load + prepare the series
# ------------------------------------------------------------------------------
log_msg("Reading quarterly series:", PATHS$quarterly_csv)
series <- readr::read_csv(PATHS$quarterly_csv, show_col_types = FALSE)

# Override the policy column with REFORM-DIRECTION events only, to match the headline LP
# (the unsigned all-event series conflates reform and retrenchment). Rebuild it straight
# from the timeline so we do NOT have to regenerate quarterly_series.csv (net_density frozen).
.poltl <- readr::read_csv(here::here("codebook", "policy_timeline.csv"), show_col_types = FALSE) %>%
  dplyr::filter(arm == "domestic_reform", direction == "reform") %>%
  dplyr::mutate(year = as.integer(substr(date, 1, 4)),
                mo = suppressWarnings(as.integer(substr(date, 6, 7))),
                mo = ifelse(is.na(mo), 6L, mo),
                quarter = (mo - 1L) %/% 3L + 1L,
                intensity = as.numeric(intensity)) %>%
  dplyr::group_by(year, quarter) %>%
  dplyr::summarise(pintens = sum(intensity), .groups = "drop")
series <- series %>%
  dplyr::select(-dplyr::any_of("policy_intensity_sum")) %>%
  dplyr::left_join(.poltl, by = c("year", "quarter")) %>%
  dplyr::mutate(policy_intensity_sum = ifelse(is.na(pintens), 0, pintens)) %>%
  dplyr::select(-pintens)
log_msg("Granger policy series = REFORM-direction domestic events only.")

if (all(is.na(series[[DISCOURSE_VAR]]))) {
  stop("`", DISCOURSE_VAR, "` is entirely NA - run Stage 1 + 01_build_series.R first.")
}

# --- handle missing journal quarters (none since corpus v2; a no-op then) ------
# vars::VAR needs a regular, gap-free series. DECIDE here how to treat the 3 gaps.
# TODO(decision): choose ONE and document it in the write-up.
#   (a) linear interpolation of the discourse series across the gap  [default below]
#   (b) drop the gap quarters and accept an irregular index -> use local projections
#   (c) re-run everything on ANNUAL data (no quarterly gaps) as the headline
GAP_STRATEGY <- "interpolate"   # one of: "interpolate", "drop"

prep <- series %>% arrange(qdate)

if (LOGIT_SHARE && DISCOURSE_VAR == "reform_share") {
  prep[[DISCOURSE_VAR]] <- logit(prep[[DISCOURSE_VAR]])
  log_msg("Applied logit transform to", DISCOURSE_VAR)
}

if (GAP_STRATEGY == "interpolate") {
  # simple linear interpolation across the (few) NA discourse points
  na_before <- sum(is.na(prep[[DISCOURSE_VAR]]))
  prep[[DISCOURSE_VAR]] <- stats::approx(
    x = prep$qdate, y = prep[[DISCOURSE_VAR]], xout = prep$qdate, rule = 2
  )$y
  log_msg("Gap strategy: interpolated", na_before, "discourse NA(s).")
} else if (GAP_STRATEGY == "drop") {
  prep <- prep %>% filter(!is.na(.data[[DISCOURSE_VAR]]))
  log_msg("Gap strategy: dropped", nrow(series) - nrow(prep), "rows (irregular index).")
}

# matrix of the endogenous variables for the VAR
# (dplyr::select qualified — vars/MASS mask select())
endo <- prep %>%
  dplyr::select(all_of(c(DISCOURSE_VAR, POLICY_VAR))) %>%
  as.data.frame()
stopifnot(nrow(endo) > (P_MAX * 4))  # sanity: enough obs for the lag budget

# ------------------------------------------------------------------------------
# 1. Stationarity tests (ADF + KPSS), level and (if needed) first difference
# ------------------------------------------------------------------------------
# ADF  H0: unit root (non-stationary)  -> small p => stationary
# KPSS H0: stationary                  -> small p => non-stationary
# Agreement (ADF rejects AND KPSS does not) => treat as stationary in levels.
run_stationarity <- function(x, name) {
  x <- as.numeric(stats::na.omit(x))
  adf  <- suppressWarnings(tseries::adf.test(x))
  kpss <- suppressWarnings(tseries::kpss.test(x))
  data.frame(
    series      = name,
    n           = length(x),
    adf_stat    = unname(adf$statistic),
    adf_p       = adf$p.value,
    kpss_stat   = unname(kpss$statistic),
    kpss_p      = kpss$p.value,
    stringsAsFactors = FALSE
  )
}

stat_levels <- bind_rows(
  run_stationarity(endo[[DISCOURSE_VAR]], paste0(DISCOURSE_VAR, " [level]")),
  run_stationarity(endo[[POLICY_VAR]],    paste0(POLICY_VAR, " [level]"))
)
stat_diff <- bind_rows(
  run_stationarity(diff(endo[[DISCOURSE_VAR]]), paste0(DISCOURSE_VAR, " [diff]")),
  run_stationarity(diff(endo[[POLICY_VAR]]),    paste0(POLICY_VAR, " [diff]"))
)
stationarity <- bind_rows(stat_levels, stat_diff)
readr::write_csv(stationarity, file.path(PATHS$out_tables, "stationarity_tests.csv"))
log_msg("Wrote stationarity tests -> outputs/tables/stationarity_tests.csv")

# Decide differencing order from the tests.
# TODO(decision): inspect the table and set DIFF below. Default d = 1 is a safe
#   start for trend-bearing share/intensity series; revisit per the test results.
DIFF <- 1L
endo_used <- if (DIFF > 0) as.data.frame(lapply(endo, diff, differences = DIFF)) else endo
log_msg("Using d =", DIFF, "differencing for the VAR (k =", ncol(endo_used),
        "series,", nrow(endo_used), "obs).")

# ------------------------------------------------------------------------------
# 2. VAR lag selection (capped at P_MAX)
# ------------------------------------------------------------------------------
sel <- vars::VARselect(endo_used, lag.max = P_MAX, type = "const")
lag_tbl <- as.data.frame(t(sel$selection))
names(lag_tbl) <- names(sel$selection)
lag_tbl$note <- sprintf("lag.max capped at %d (short-series constraint)", P_MAX)
readr::write_csv(lag_tbl, file.path(PATHS$out_tables, "var_lag_selection.csv"))
log_msg("Lag selection (AIC/HQ/SC/FPE):",
        paste(names(sel$selection), unname(sel$selection), sep = "=", collapse = "  "))

# Prefer the parsimonious BIC/SC choice given the short series; floor at 1.
P_SELECTED <- max(1L, unname(sel$selection["SC(n)"]))
log_msg("Selected VAR lag p =", P_SELECTED, "(BIC/SC, floored at 1).")

# ------------------------------------------------------------------------------
# 3. Fit VAR + Granger causality (both directions)
# ------------------------------------------------------------------------------
var_fit <- vars::VAR(endo_used, p = P_SELECTED, type = "const")
saveRDS(var_fit, PATHS$var_rds)
log_msg("Fitted + saved VAR(", P_SELECTED, ") -> outputs/timeseries/var_model.rds")

# vars::causality() tests whether the *named* variable Granger-causes the rest.
gc_discourse <- vars::causality(var_fit, cause = DISCOURSE_VAR)  # discourse -> policy
gc_policy    <- vars::causality(var_fit, cause = POLICY_VAR)     # policy -> discourse

# bivariate cross-check with lmtest::grangertest (uses the chosen lag order)
gt_d2p <- lmtest::grangertest(endo_used[[POLICY_VAR]] ~ endo_used[[DISCOURSE_VAR]],
                              order = P_SELECTED)
gt_p2d <- lmtest::grangertest(endo_used[[DISCOURSE_VAR]] ~ endo_used[[POLICY_VAR]],
                              order = P_SELECTED)

granger <- data.frame(
  direction = c("discourse -> policy", "policy -> discourse"),
  test      = "vars::causality (Granger F)",
  statistic = c(unname(gc_discourse$Granger$statistic),
                unname(gc_policy$Granger$statistic)),
  p_value   = c(gc_discourse$Granger$p.value, gc_policy$Granger$p.value),
  lmtest_F  = c(gt_d2p$F[2], gt_p2d$F[2]),
  lmtest_p  = c(gt_d2p$`Pr(>F)`[2], gt_p2d$`Pr(>F)`[2]),
  lag       = P_SELECTED,
  stringsAsFactors = FALSE
)
readr::write_csv(granger, file.path(PATHS$out_tables, "granger_tests.csv"))
log_msg("Wrote Granger tests -> outputs/tables/granger_tests.csv")
# READING IT:
#   discourse->policy significant & policy->discourse not  => PRECEDE (signaling)
#   policy->discourse significant & discourse->policy not  => FOLLOW  (justification)
#   neither significant but strong lag-0 corr (see CCF)     => COINCIDE (coordination)

# ------------------------------------------------------------------------------
# 4. Impulse-response functions with bootstrap CIs
# ------------------------------------------------------------------------------
# Two responses of interest:
#   policy response to a DISCOURSE shock  (does discourse lead policy?)
#   discourse response to a POLICY shock  (does policy lead discourse?)
irf_d <- vars::irf(var_fit, impulse = DISCOURSE_VAR, response = POLICY_VAR,
                   n.ahead = IRF_HORIZON, boot = TRUE, runs = IRF_BOOT_N)
irf_p <- vars::irf(var_fit, impulse = POLICY_VAR, response = DISCOURSE_VAR,
                   n.ahead = IRF_HORIZON, boot = TRUE, runs = IRF_BOOT_N)

tidy_irf <- function(irf_obj, impulse, response) {
  data.frame(
    impulse  = impulse,
    response = response,
    h        = 0:IRF_HORIZON,
    irf      = as.numeric(irf_obj$irf[[impulse]][, response]),
    lower    = as.numeric(irf_obj$Lower[[impulse]][, response]),
    upper    = as.numeric(irf_obj$Upper[[impulse]][, response]),
    stringsAsFactors = FALSE
  )
}
irf_out <- bind_rows(
  tidy_irf(irf_d, DISCOURSE_VAR, POLICY_VAR),
  tidy_irf(irf_p, POLICY_VAR, DISCOURSE_VAR)
)
readr::write_csv(irf_out, PATHS$irf_csv)
log_msg("Wrote IRF estimates (point + bootstrap CIs) -> outputs/timeseries/irf_estimates.csv")

# ------------------------------------------------------------------------------
# 5. Robustness
# ------------------------------------------------------------------------------
# 5a. Lag sensitivity: re-run Granger across p = 1..P_MAX and record p-values.
lag_sweep <- lapply(seq_len(P_MAX), function(p) {
  fit_p <- vars::VAR(endo_used, p = p, type = "const")
  d2p <- vars::causality(fit_p, cause = DISCOURSE_VAR)$Granger$p.value
  p2d <- vars::causality(fit_p, cause = POLICY_VAR)$Granger$p.value
  data.frame(lag = p, granger_p_discourse_to_policy = d2p,
             granger_p_policy_to_discourse = p2d)
}) %>% bind_rows()
readr::write_csv(lag_sweep, file.path(PATHS$out_tables, "granger_lag_sensitivity.csv"))
log_msg("Wrote lag sensitivity -> outputs/tables/granger_lag_sensitivity.csv")

# 5b. Annual aggregation cross-check.
# TODO: collapse `series` to ~33 annual points (mean reform_share, summed policy
#   intensity per year), re-run ADF/KPSS + a small VAR/Granger. Fewer obs but no
#   quarterly gaps and less extraction noise. Report alongside the quarterly VAR.

# 5c. Local projections (Jorda 2005) as the robust alternative.
# TODO: for h = 0..H, regress  y_{t+h} ~ shock_{t} + controls (lagged y, x), and
#   read the sequence of h-coefficients as the impulse response. More robust to
#   misspecification and to the short/irregular index than a full VAR; recommended
#   as the PRIMARY method if VAR diagnostics (stability/whiteness) fail.
#   Stability/residual checks to run first: vars::roots(var_fit) (< 1) and
#   vars::serial.test(var_fit) (Portmanteau for residual autocorrelation).

log_msg("02_var_granger.R complete.")
