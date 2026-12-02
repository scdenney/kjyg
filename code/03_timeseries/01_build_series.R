# ==============================================================================
# 01_build_series.R  --  Build the merged quarterly time series for Stage 3
#
# WHAT IT DOES
#   1. Reads Stage 1 article-level labels (outputs/classification/labels.jsonl)
#      and the corpus (data/corpus/kjyg.parquet).
#   2. Aggregates to a QUARTERLY reform-discourse series:
#        - reform_share        : fraction of articles labelled reform in the quarter
#        - reform_share_<sub>  : fraction by subtype (if subtypes present)
#        - n_articles          : per-quarter denominator (from the corpus)
#   3. Reads the domain-coded policy timeline (codebook/policy_timeline.csv) and
#      aggregates to a QUARTERLY policy-event intensity series.
#   4. Joins both onto the full regular quarterly grid 1987-Q1..2020-Q4, keeping
#      any missing journal quarters EXPLICIT (none since corpus v2; v1 lacked 1995-4, 2019-4, 2020-3).
#   5. Writes a tidy merged series to outputs/timeseries/quarterly_series.csv.
#
# INPUTS
#   outputs/classification/labels.jsonl   (Stage 1; one JSON object per article)
#   data/corpus/kjyg.parquet              (corpus; provides quarter + denominator)
#   codebook/policy_timeline.csv          (DOMAIN INPUT - user-coded; template
#                                          auto-written here if missing)
#
# OUTPUT
#   outputs/timeseries/quarterly_series.csv
#
# HOW TO RUN (from anywhere inside the repo)
#   Rscript code/03_timeseries/01_build_series.R
#
# NOTES
#   - This script is local/lightweight (no HPC). Stage 1 (which PRODUCES
#     labels.jsonl) is the part that runs on ALICE; see code/01_classify.
#   - Idempotent: re-running overwrites quarterly_series.csv.
# ==============================================================================

source(here::here("code", "03_timeseries", "00_utils.R"))
suppressPackageStartupMessages({
  library(jsonlite)
  library(nanoparquet)   # lightweight parquet reader (no arrow C++ dependency)
})

# ------------------------------------------------------------------------------
# 0. Expected schemas (documented so the user knows what Stage 1 must emit)
# ------------------------------------------------------------------------------
# labels.jsonl  -- one object per line (the resolved Stage 1 schema; codebook/DECISIONS.md):
#   {"id":"...", "year_issue":"2002-3", "reform_class":"reform",
#    "subtypes":["enterprise_autonomy","price_marketization"],
#    "external_opening":false, "sector":"industry", "confidence":"high"}
# Quarterly aggregation uses `year_issue` directly (no row-level corpus join needed):
#   - reform_class    : "reform" | "retrench" | "neither"  -> reform_share, retrench_share,
#                       net_reform = reform_share - retrench_share (the headline series).
#   - subtypes        : LIST (multi-label) -> per-subtype shares (an article can count in several).
#   - external_opening: bool -> external_opening_share (the SEPARATE D1 arm, NOT domestic reform).
#   - sector          : industry/agriculture/services/general -> sector-conditioned shares (D2),
#                       matched against policy_timeline.csv `category`.
#
# policy_timeline.csv -- one row per policy EVENT, with an `arm` column (D1/D4):
#   arm == "domestic_reform"  -> the primary lead/lag test vs net_reform
#   arm == "external_opening" -> matched against external_opening_share, NOT net_reform
#   arm == "robustness_only"  -> excluded from the primary test (2019/2020-08; circularity/censoring)

LABEL_KEY <- "year_issue"   # quarterly key; Stage 1 emits it (interface contract, CLAUDE.md)

# ------------------------------------------------------------------------------
# 1. Policy timeline: write a template if the domain input is absent
# ------------------------------------------------------------------------------
write_policy_template <- function(path) {
  log_msg("No policy timeline found; writing TEMPLATE to", path)
  log_msg("  --> This is a DOMAIN INPUT. Fill it in before the series is meaningful.")
  template <- data.frame(
    # ISO date of the policy event (YYYY-MM-DD). Quarter is derived from this.
    date        = c("2002-07-01", "2012-06-28", "2014-05-30"),
    # short description (free text)
    event       = c("July 1st Economic Management Improvement Measures (7.1 조치)",
                    "6.28 measures (농업/기업 관리 시범)",
                    "5.30 measures / 우리식 경제관리방법"),
    # policy category (controlled vocab - align with Stage 1 subtypes where possible)
    category    = c("enterprise", "agriculture", "enterprise"),
    # intensity / magnitude of the change, e.g. 1 (minor) .. 3 (major).
    # TODO(domain): define and apply a consistent intensity scale.
    intensity   = c(3, 2, 3),
    # signaling/anticipation note: was the change pre-announced/trailed? free text.
    signaling   = c("", "", ""),
    # provenance for the coding (citation / document)
    source      = c("", "", ""),
    stringsAsFactors = FALSE
  )
  readr::write_csv(template, path)
}

if (!file.exists(PATHS$policy_csv)) {
  write_policy_template(PATHS$policy_csv)
}

# ------------------------------------------------------------------------------
# 2. Load corpus -> per-quarter article counts (denominator) and quarter map
# ------------------------------------------------------------------------------
log_msg("Reading corpus:", PATHS$corpus)
corpus <- nanoparquet::read_parquet(PATHS$corpus)[,
  c("title", "author", "year_issue", "word_count", "file_path", "source")] %>%
  as.data.frame()

corpus <- corpus %>%
  mutate(parse_year_issue(year_issue)[c("year", "quarter", "qdate")])

# per-quarter denominator (total articles published that quarter)
denom <- corpus %>%
  group_by(year, quarter) %>%
  summarise(n_articles = n(), .groups = "drop")

# ------------------------------------------------------------------------------
# 3. Load Stage 1 labels -> per-quarter reform share (+ by subtype)
# ------------------------------------------------------------------------------
if (!file.exists(PATHS$labels)) {
  log_msg("WARNING: Stage 1 labels not found at", PATHS$labels)
  log_msg("  --> Run Stage 1 (code/01_classify) first. Writing an EMPTY reform series so")
  log_msg("      the downstream grid still builds; reform columns will be NA.")
  reform_q <- denom %>% mutate(n_labelled = NA_integer_, reform_share = NA_real_,
                               retrench_share = NA_real_, net_reform = NA_real_,
                               external_opening_share = NA_real_)
  subtype_wide <- NULL
} else {
  log_msg("Reading Stage 1 labels:", PATHS$labels)
  labels <- jsonlite::stream_in(file(PATHS$labels), verbose = FALSE) %>%
    as.data.frame()

  # Stage 1 emits `year_issue` (interface contract) -> derive (year, quarter)
  # directly; no per-article corpus join is needed for quarterly aggregation.
  stopifnot("year_issue" %in% names(labels), "reform_class" %in% names(labels))
  # Rows labelled `neither` automatically because the article had no text (empty_content)
  # were never read by the model; they are excluded from the classifier denominators. The
  # 81 such articles now have OCR text in corpus v2 but no label under the current prompt.
  labels_q <- labels %>%
    mutate(year    = as.integer(sub("-.*$", "", year_issue)),
           quarter = as.integer(sub("^.*-", "", year_issue))) %>%
    filter(!is.na(year),
           !("empty_content" %in% names(.)) | is.na(empty_content) | !empty_content)

  # Primary 3-valued series: reform/retrench shares + the headline `net_reform`
  # (= reform_share - retrench_share). external_opening is a SEPARATE arm (D1).
  reform_q <- labels_q %>%
    group_by(year, quarter) %>%
    summarise(
      n_labelled             = n(),
      n_reform               = sum(reform_class == "reform",   na.rm = TRUE),
      n_retrench             = sum(reform_class == "retrench", na.rm = TRUE),
      reform_share           = n_reform   / n_labelled,
      retrench_share         = n_retrench / n_labelled,
      net_reform             = (n_reform - n_retrench) / n_labelled,
      external_opening_share = mean(as.logical(external_opening), na.rm = TRUE),
      .groups = "drop"
    )

  # By-subtype shares (MULTI-LABEL): unnest the `subtypes` list-column; an article
  # can contribute to several subtypes.
  if ("subtypes" %in% names(labels_q)) {
    subtype_wide <- labels_q %>%
      filter(reform_class %in% c("reform", "retrench")) %>%
      tidyr::unnest_longer(subtypes, values_to = "subtype", keep_empty = FALSE) %>%
      filter(!is.na(subtype), subtype != "") %>%
      count(year, quarter, subtype, name = "n_sub") %>%
      left_join(reform_q %>% select(year, quarter, n_labelled),
                by = c("year", "quarter")) %>%
      mutate(share = n_sub / n_labelled,
             subtype = paste0("share_", gsub("[^A-Za-z0-9]+", "_", subtype))) %>%
      select(year, quarter, subtype, share) %>%
      tidyr::pivot_wider(names_from = subtype, values_from = share, values_fill = 0)
  } else {
    log_msg("No `subtypes` column in labels; skipping by-subtype series.")
    subtype_wide <- NULL
  }
}

# ------------------------------------------------------------------------------
# 4. Policy timeline -> quarterly policy-event intensity
# ------------------------------------------------------------------------------
log_msg("Reading policy timeline:", PATHS$policy_csv)
policy <- readr::read_csv(PATHS$policy_csv, show_col_types = FALSE)

# Respect the `arm` column (D1/D4): the PRIMARY lead/lag test (vs net_reform) uses
# only domestic_reform events. external_opening events match external_opening_share;
# robustness_only events (2019/2020-08) are held out of the primary series.
if ("arm" %in% names(policy)) {
  log_msg("  arm split:", paste(names(table(policy$arm)), table(policy$arm),
                                sep = "=", collapse = "  "))
  policy_external <- policy %>% filter(arm == "external_opening")   # for the external arm
  policy <- policy %>% filter(arm == "domestic_reform")             # primary series
} else {
  log_msg("  no `arm` column; treating all events as domestic_reform.")
}

# Map each event's ISO date to (year, quarter), then aggregate.
# policy_intensity_sum : sum of intensities of events in the quarter (event "load")
# policy_n_events      : count of events in the quarter
# policy_any           : 0/1 indicator that a policy event occurred
# policy_reform_sum    : sum of intensities of REFORM-direction events only -- the series every
#                        timing test uses (policy_intensity_sum also adds retrenchment events)
if (nrow(policy) > 0 && "date" %in% names(policy)) {
  # Dates have mixed precision (YYYY, YYYY-MM, YYYY-MM-DD). Parse year + month
  # directly; a missing month defaults to mid-year (month 6 -> Q2).
  policy <- policy %>%
    mutate(
      year    = as.integer(substr(date, 1, 4)),
      .mm     = suppressWarnings(as.integer(substr(date, 6, 7))),
      .mm     = ifelse(is.na(.mm), 6L, .mm),
      quarter = as.integer((.mm - 1) %/% 3 + 1),
      intensity = suppressWarnings(as.numeric(intensity))
    )
  policy_q <- policy %>%
    group_by(year, quarter) %>%
    summarise(
      policy_n_events      = n(),
      policy_intensity_sum = sum(intensity, na.rm = TRUE),
      policy_reform_sum    = sum(intensity[direction == "reform"], na.rm = TRUE),
      policy_any           = 1L,
      .groups = "drop"
    )
} else {
  log_msg("Policy timeline empty; policy series will be all-zero on the grid.")
  policy_q <- data.frame(year = integer(0), quarter = integer(0),
                         policy_n_events = integer(0),
                         policy_intensity_sum = numeric(0),
                         policy_reform_sum = numeric(0),
                         policy_any = integer(0))
}

# ------------------------------------------------------------------------------
# 5. Assemble onto the full regular quarterly grid (gaps stay explicit)
# ------------------------------------------------------------------------------
grid <- make_quarter_grid()   # year, quarter, year_issue, qdate, observed

series <- grid %>%
  left_join(denom,    by = c("year", "quarter")) %>%
  left_join(reform_q, by = c("year", "quarter")) %>%
  left_join(policy_q, by = c("year", "quarter"))

if (!is.null(subtype_wide)) {
  series <- series %>% left_join(subtype_wide, by = c("year", "quarter"))
}

# Lexical reform-discourse-density series (06_density_series.py): a continuous,
# seed-lexicon salience measure, used as the PRIMARY discourse signal alongside
# the (conservative) LLM net_reform. Merge if present.
density_csv <- here::here("outputs", "timeseries", "density_series.csv")
if (file.exists(density_csv)) {
  dens <- readr::read_csv(density_csv, show_col_types = FALSE) %>%
    dplyr::select(year, quarter, reform_density, retrench_density, net_density,
                  reform_any_share, retrench_any_share)
  series <- series %>% left_join(dens, by = c("year", "quarter"))
  log_msg("Merged lexical density series (reform_density, net_density, ...).")
}

series <- series %>%
  mutate(
    # Policy columns: on observed-but-no-event quarters, a policy event genuinely
    # did NOT occur -> fill 0. On UNOBSERVED quarters (missing journal), leave NA
    # for the discourse side; policy is independent of the journal so still 0.
    policy_n_events      = ifelse(is.na(policy_n_events), 0L, policy_n_events),
    policy_intensity_sum = ifelse(is.na(policy_intensity_sum), 0, policy_intensity_sum),
    policy_reform_sum    = ifelse(is.na(policy_reform_sum), 0, policy_reform_sum),
    policy_any           = ifelse(is.na(policy_any), 0L, policy_any)
  ) %>%
  arrange(year, quarter)

# Explicit handling of missing journal quarters (MISSING_QUARTERS; empty since corpus v2):
# discourse-side columns remain NA there. Downstream (02_) must DECIDE how to
# treat them (interpolate / drop / annualize) - we do NOT silently fill here.
n_missing <- sum(!series$observed)
log_msg("Grid built:", nrow(series), "quarters;", n_missing,
        "unobserved (discourse NA):", paste(MISSING_QUARTERS, collapse = ", "))

# Column order: identifiers first, then discourse, then policy.
id_cols      <- c("year_issue", "year", "quarter", "qdate", "observed", "n_articles")
discourse    <- intersect(c("n_labelled", "n_reform", "n_retrench",
                            "reform_share", "retrench_share", "net_reform",
                            "external_opening_share",
                            "reform_density", "retrench_density", "net_density",
                            "reform_any_share", "retrench_any_share",
                            grep("^share_", names(series), value = TRUE)),
                          names(series))
policy_cols  <- c("policy_n_events", "policy_intensity_sum", "policy_reform_sum", "policy_any")
series <- series %>% select(all_of(id_cols), all_of(discourse), all_of(policy_cols))

readr::write_csv(series, PATHS$quarterly_csv)
log_msg("Wrote merged quarterly series ->", PATHS$quarterly_csv,
        sprintf("(%d rows x %d cols)", nrow(series), ncol(series)))
