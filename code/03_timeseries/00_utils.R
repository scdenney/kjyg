# ==============================================================================
# 00_utils.R  --  Stage 3 (time-series) shared helpers
#
# WHAT THIS IS
#   Shared paths, packages, a ggplot theme, and small helper functions used by
#   all Stage 3 scripts. Sourced at the top of 01_/02_/03_; not run on its own.
#
# CONVENTIONS
#   - Paths are resolved with here::here() relative to the project root
#     (<repo-root>/kjyg). Never hardcode absolute paths in scripts.
#   - Outputs go under outputs/{timeseries,figures,tables}/.
#   - Intermediate artifacts go under data/processed/ (gitignored).
#
# REQUIRED PACKAGES (one-time install; uncomment and run once):
#   install.packages(c(
#     "here",      # project-root-relative paths
#     "dplyr",     # data wrangling
#     "tidyr",     # complete()/pivots for the regular quarterly grid
#     "readr",     # read/write csv
#     "jsonlite",  # read outputs/classification/labels.jsonl
#     "nanoparquet", # read data/corpus/kjyg.parquet (lightweight; no arrow C++ dep)
#     "ggplot2",   # figures
#     "vars",      # VAR estimation, VARselect, causality(), irf()
#     "tseries",   # adf.test, kpss.test
#     "urca",      # ur.df, ur.kpss (richer unit-root / stationarity tests)
#     "lmtest"     # grangertest() (bivariate cross-check of vars::causality)
#   ))
# ==============================================================================

suppressPackageStartupMessages({
  library(here)
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
})

# --- EB Garamond for figures (match the EB Garamond paper body; roc-natid-cbc house
#     style). Registered via showtext when the OTFs are present; otherwise figures fall
#     back to the ggplot default family (KJYG_FONT = "").
KJYG_FONT <- ""
local({
  dirs <- path.expand(c("~/Library/Fonts", "~/.local/share/fonts", "/usr/share/fonts/OTF"))   # macOS, Linux user, Linux system
  dir  <- dirs[file.exists(file.path(dirs, "EBGaramond-Regular.otf"))][1]
  reg  <- file.path(dir, "EBGaramond-Regular.otf")
  if (requireNamespace("showtext", quietly = TRUE) &&
      requireNamespace("sysfonts", quietly = TRUE) && !is.na(dir)) {
    sysfonts::font_add(
      "EB Garamond", regular = reg,
      bold       = file.path(dir, "EBGaramond-Bold.otf"),
      italic     = file.path(dir, "EBGaramond-Italic.otf"),
      bolditalic = file.path(dir, "EBGaramond-BoldItalic.otf"))
    showtext::showtext_auto()
    showtext::showtext_opts(dpi = 300)
    KJYG_FONT <<- "EB Garamond"
  }
})

# ------------------------------------------------------------------------------
# Paths (all relative to project root via here::here())
# ------------------------------------------------------------------------------
PATHS <- list(
  corpus         = here::here("data", "corpus", "kjyg.parquet"),
  labels         = here::here("outputs", "classification", "labels.jsonl"),
  policy_csv     = here::here("codebook", "policy_timeline.csv"),

  # Stage 3 outputs
  out_ts         = here::here("outputs", "timeseries"),
  out_tables     = here::here("outputs", "tables"),
  out_figs       = here::here("outputs", "figures"),
  processed      = here::here("data", "processed"),

  # named artifacts
  quarterly_csv  = here::here("outputs", "timeseries", "quarterly_series.csv"),
  var_rds        = here::here("outputs", "timeseries", "var_model.rds"),
  irf_csv        = here::here("outputs", "timeseries", "irf_estimates.csv")
)

# Make sure output dirs exist (idempotent).
.ensure_dirs <- function() {
  for (d in c(PATHS$out_ts, PATHS$out_tables, PATHS$out_figs, PATHS$processed)) {
    if (!dir.exists(d)) dir.create(d, recursive = TRUE, showWarnings = FALSE)
  }
}
.ensure_dirs()

# ------------------------------------------------------------------------------
# Quarterly calendar
# ------------------------------------------------------------------------------
# The journal is quarterly; year_issue "YYYY-N" (N in 1..4) maps to calendar
# quarter N of year YYYY. Known missing issues (no journal published / not in
# corpus). Corpus v1 lacked 1995-4, 2019-4 and 2020-3; the 2026-09 supplement
# (corpus v2, docs/corpus_v2_2026-09-23.md) supplies all three, so none remain.
MISSING_QUARTERS <- character(0)

# Study window (inclusive). Corpus runs 1987..2020.
YEAR_MIN <- 1987L
YEAR_MAX <- 2020L

#' Parse "YYYY-N" into year (int), quarter (int), and a sortable decimal date.
#' @return data.frame with columns year_issue, year, quarter, qdate
parse_year_issue <- function(year_issue) {
  parts <- strsplit(as.character(year_issue), "-", fixed = TRUE)
  year    <- vapply(parts, function(p) as.integer(p[[1]]), integer(1))
  quarter <- vapply(parts, function(p) as.integer(p[[2]]), integer(1))
  data.frame(
    year_issue = year_issue,
    year       = year,
    quarter    = quarter,
    # decimal date at quarter midpoint, e.g. 1987-Q1 -> 1987.125
    qdate      = year + (quarter - 1) / 4 + 1 / 8,
    stringsAsFactors = FALSE
  )
}

#' Build the full regular quarterly grid for the study window.
#' Adds an `observed` flag (FALSE for MISSING_QUARTERS) so gaps stay explicit.
make_quarter_grid <- function(year_min = YEAR_MIN, year_max = YEAR_MAX) {
  grid <- expand.grid(year = year_min:year_max, quarter = 1:4) %>%
    arrange(year, quarter) %>%
    mutate(
      year_issue = paste(year, quarter, sep = "-"),
      qdate      = year + (quarter - 1) / 4 + 1 / 8,
      observed   = !(year_issue %in% MISSING_QUARTERS)
    )
  grid
}

# ------------------------------------------------------------------------------
# Plot theme + savers
# ------------------------------------------------------------------------------
theme_kjyg <- function(base_size = 11) {
  theme_minimal(base_size = base_size, base_family = KJYG_FONT) +
    theme(
      text             = element_text(family = KJYG_FONT),
      panel.grid.minor = element_blank(),
      plot.title       = element_text(face = "bold"),
      plot.subtitle    = element_text(colour = "grey30"),
      legend.position  = "bottom",
      strip.text       = element_text(face = "bold")
    )
}

#' Save a ggplot as both PDF and PNG into outputs/figures/ with a numbered name.
#' @param plot   a ggplot object
#' @param name   base file name without extension, e.g. "01_timeline"
save_fig <- function(plot, name, width = 8, height = 4.5, dpi = 300) {
  pdf_path <- file.path(PATHS$out_figs, paste0(name, ".pdf"))
  png_path <- file.path(PATHS$out_figs, paste0(name, ".png"))
  ggsave(pdf_path, plot, width = width, height = height)
  ggsave(png_path, plot, width = width, height = height, dpi = dpi)
  invisible(c(pdf_path, png_path))
}

# ------------------------------------------------------------------------------
# Small utilities
# ------------------------------------------------------------------------------
log_msg <- function(...) cat(sprintf("[%s] ", format(Sys.time(), "%H:%M:%S")), ..., "\n")

#' Logit / inverse-logit for transforming a bounded share before differencing.
#' eps guards against 0/1. (See 02_var_granger.R for where this is applied.)
logit     <- function(p, eps = 1e-4) log((pmin(pmax(p, eps), 1 - eps)) / (1 - pmin(pmax(p, eps), 1 - eps)))
inv_logit <- function(x) 1 / (1 + exp(-x))
