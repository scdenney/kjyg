# ==============================================================================
# 03_figures.R  --  Stage 3 figures
#
# WHAT IT DOES
#   Renders the Stage 3 figures to outputs/figures/ as both PDF and PNG:
#     01_timeline : the three-track policy-event timeline (domestic reform,
#                   external opening, retrenchment), keyed to the events table.
#     02_ccf    : cross-correlation function between discourse and policy (the
#                 lag-by-lag picture that distinguishes PRECEDE / COINCIDE / FOLLOW).
#     03_irf    : impulse-response functions with bootstrap CIs (both directions).
#
# INPUTS
#   outputs/timeseries/quarterly_series.csv   (from 01_build_series.R)
#   outputs/timeseries/irf_estimates.csv      (from 02_var_granger.R)
#
# OUTPUTS
#   outputs/figures/01_timeline.{pdf,png}
#   outputs/figures/02_ccf.{pdf,png}
#   outputs/figures/03_irf.{pdf,png}
#
# HOW TO RUN
#   Rscript code/03_timeseries/03_figures.R
# ==============================================================================

source(here::here("code", "03_timeseries", "00_utils.R"))

# Keep these aligned with 02_var_granger.R. DISCOURSE_VAR feeds the CCF below; the
# discourse series itself is main-text Figure 2 (12_measure_views, 14_vocab_split.py).
DISCOURSE_VAR <- "net_density"
POLICY_VAR    <- "policy_reform_sum"    # reform-direction domestic events, as in every timing test (was policy_intensity_sum, which adds retrenchment)

log_msg("Reading series + IRF estimates")
series <- readr::read_csv(PATHS$quarterly_csv, show_col_types = FALSE)

# ------------------------------------------------------------------------------
# Figure 01 - the three-track policy-event timeline
# ------------------------------------------------------------------------------
# Figure 1 is the policy-event timeline alone; the discourse series is main-text Figure 2
# (12_measure_views, 14_vocab_split.py). Era shading keeps the timeline on the same calendar
# as the other figures. (missing_x is empty since corpus v2 covers all 136 quarters.)
missing_x <- series %>% filter(!observed) %>% pull(qdate)

year_breaks   <- seq(1990, 2020, 5)                     # faint 5-year guides + labels
year_ticks    <- 1987:2020                              # a tick at EVERY year (labels only on 5s)
year_lab      <- function(b) ifelse(!is.na(b) & b %% 5 == 0, as.character(b), "")

# leadership eras: Kim Il-sung (<=1994), Kim Jong-il (1995-2011), Kim Jong-un (2012-).
# Boundaries at qdate ~1995.0 and ~2012.0 -- the cut-points the analysis uses as controls.
xr    <- range(series$qdate, na.rm = TRUE)
b_kji <- 1995.0; b_kju <- 2012.0
eras  <- data.frame(
  label = c("Kim Il-sung", "Kim Jong-il", "Kim Jong-un"),
  x     = c((xr[1] + b_kji) / 2, (b_kji + b_kju) / 2, (b_kju + xr[2]) / 2)
)

# --- policy events: domestic-reform arm (headline) + external-opening arm (the separately
# --- tested opening arm; shown so nothing is hidden). parse date -> qdate, number by time.
pe <- readr::read_csv(here::here("codebook", "policy_timeline.csv"),
                      show_col_types = FALSE) %>%
  filter(arm %in% c("domestic_reform", "external_opening")) %>%
  mutate(
    yr = as.integer(substr(date, 1, 4)),
    mo = suppressWarnings(as.integer(substr(date, 6, 7))),
    mo = ifelse(is.na(mo), 6L, mo),
    quarter = (mo - 1L) %/% 3L + 1L,
    qdate   = yr + (quarter - 0.5) / 4,
    intensity = as.integer(intensity),
    kind = dplyr::case_when(
      arm == "external_opening" ~ "External opening",
      direction == "reform"     ~ "Reform",
      TRUE                      ~ "Retrenchment")
  ) %>%
  arrange(qdate) %>%
  mutate(idx = row_number(),
         dir = factor(kind, levels = c("Reform", "Retrenchment", "External opening"))) %>%
  # de-overlap within each track only (markers on different tracks cannot collide): each
  # event is drawn at its date or 0.8yr right of the previous event on its track, whichever
  # is later, so date order is preserved (the earlier cross-track clustering drew event 9
  # left of event 8 and event 21 left of event 20). `xd` is a display x for markers/labels.
  group_by(dir) %>%
  mutate(xd = Reduce(function(a, b) max(b, a + 0.8), qdate, accumulate = TRUE)) %>%
  ungroup()

# write the numbered-events table (LaTeX) for the figure note + prose cross-ref
ev_tab <- pe %>% transmute(
  no = idx, date = date, dir = as.character(dir), intensity = intensity,
  event = gsub("&", "\\\\&", event_en))
readr::write_csv(ev_tab, here::here("outputs", "tables", "policy_events_numbered.csv"))

# shared era backdrop (applied identically to both aligned panels)
era_band <- function(ymin, ymax) list(
  annotate("rect", xmin = b_kji, xmax = b_kju, ymin = ymin, ymax = ymax,
           fill = "grey85", alpha = 0.40),
  geom_vline(xintercept = c(b_kji, b_kju), colour = "grey45", linewidth = 0.4),
  if (length(missing_x)) geom_vline(xintercept = missing_x,
                                    linetype = "dotted", colour = "grey75") else NULL
)

# ---- Figure 01: the THREE-TRACK policy timeline (the trifurcation) ----------------
# Each policy type gets its own horizontal track so the three streams are visually
# distinct: domestic reform (top), external opening (middle), retrenchment (bottom).
# Within a track, intensity is shown as 1-3 stacked markers; numbers key to tab:events.
track_y <- c(Reform = 3, `External opening` = 2, Retrenchment = 1)
pe <- pe %>% mutate(ty = unname(track_y[as.character(dir)]))
pe_circles <- pe %>%
  tidyr::uncount(intensity, .remove = FALSE) %>%
  group_by(idx) %>% mutate(stack = row_number()) %>% ungroup() %>%
  mutate(cy = ty + (stack - 1) * 0.17)
# Number label sits a constant 0.23 above the TOP marker of each stack, not a flat 0.40
# above the track baseline. A 3-high stack tops out at ty + 0.34, so the old fixed 0.40
# left only 0.06 of clearance and the label collided with its own top glyph (events 4, 9,
# 10, 12, 17, 24). pmax() pins the 1- and 2-high stacks at their original 0.40 baseline
# (already >= 0.23 above their tops), so only the intensity-3 labels lift, to ty + 0.57.
pe_labels <- pe %>% mutate(cy = ty + pmax(0.40, (intensity - 1) * 0.17 + 0.23))
p_bot <- ggplot(pe) +
  era_band(0.4, 4.25) +
  geom_text(data = eras, inherit.aes = FALSE, fontface = "italic",
            aes(x = x, y = 4.05, label = label), size = 2.8, colour = "grey20") +
  geom_vline(xintercept = year_breaks, colour = "grey88", linewidth = 0.25) +
  geom_hline(yintercept = c(1, 2, 3), colour = "grey90", linewidth = 0.3) +
  geom_segment(aes(x = qdate, xend = xd, y = ty - 0.30, yend = ty - 0.06),
               colour = "grey80", linewidth = 0.25) +
  geom_point(data = pe_circles, aes(xd, cy, shape = dir, colour = dir, fill = dir),
             size = 1.7, stroke = 0.5) +
  geom_text(data = pe_labels, aes(xd, cy, label = idx), size = 2.5, colour = "grey20") +
  scale_shape_manual(values = c(Reform = 21, Retrenchment = 21, `External opening` = 24), guide = "none") +
  scale_colour_manual(values = c(Reform = "grey15", Retrenchment = "firebrick",
                                 `External opening` = "steelblue"), name = NULL) +
  scale_fill_manual(values = c(Reform = "grey15", Retrenchment = "firebrick",
                               `External opening` = "steelblue"), name = NULL) +
  scale_y_continuous(limits = c(0.4, 4.35), breaks = c(1, 2, 3),
                     labels = c("Retrench-\nment", "External\nopening", "Domestic\nreform")) +
  scale_x_continuous(limits = xr, breaks = year_breaks, minor_breaks = year_ticks,
                     expand = expansion(mult = 0.01), guide = guide_axis(minor.ticks = TRUE)) +
  labs(x = NULL, y = NULL) +
  theme_kjyg(base_size = 9) +
  theme(legend.position = "none", panel.grid = element_blank(),   # tracks are named on the y-axis
        axis.text.y = element_text(size = 7, colour = "grey25", lineheight = 0.85),
        axis.ticks.x = element_line(colour = "grey55", linewidth = 0.3),
        axis.minor.ticks.x.bottom = element_line(colour = "grey60", linewidth = 0.25))

# Included at .95\textwidth = 6.175 in (main.tex, 1in margins), so the figure is drawn at that
# width: scale factor 1, every text element prints at >= 7 pt. PDF via cairo_pdf embeds fonts.
ggsave(file.path(PATHS$out_figs, "01_timeline.pdf"), p_bot, width = 6.175, height = 2.9, device = cairo_pdf)
ggsave(file.path(PATHS$out_figs, "01_timeline.png"), p_bot, width = 6.175, height = 2.9, dpi = 300)
log_msg("Saved outputs/figures/01_timeline.{pdf,png} + outputs/tables/policy_events_numbered.csv")

# ------------------------------------------------------------------------------
# Figure 02 - cross-correlation function (CCF)
# ------------------------------------------------------------------------------
# CCF(k) = corr(discourse_t, policy_{t+k}).
#   peak at k < 0  => discourse leads policy  (PRECEDE / signaling)
#   peak at k = 0  => contemporaneous         (COINCIDE / coordination)
#   peak at k > 0  => policy leads discourse  (FOLLOW  / justification)
# Use the analysis transform consistent with 02_ (here: first differences) so the
# CCF reflects the same stationary series the VAR/Granger use.
d <- series %>% arrange(qdate)
x <- diff(d[[DISCOURSE_VAR]])
y <- diff(d[[POLICY_VAR]])
ok <- is.finite(x) & is.finite(y)
ccf_obj <- stats::ccf(x[ok], y[ok], plot = FALSE, lag.max = 8)
ccf_df  <- data.frame(lag = as.numeric(ccf_obj$lag), acf = as.numeric(ccf_obj$acf))
ci <- qnorm(0.975) / sqrt(sum(ok))   # approx 95% white-noise band

p_ccf <- ggplot(ccf_df, aes(lag, acf)) +
  geom_hline(yintercept = 0, colour = "grey50") +
  geom_hline(yintercept = c(-ci, ci), linetype = "dashed", colour = "steelblue") +
  geom_segment(aes(xend = lag, yend = 0)) +
  geom_point(size = 1) +
  labs(
    title    = "Cross-correlation: reform discourse vs policy intensity (first differences)",
    subtitle = "lag<0: discourse leads (PRECEDE) | lag 0: COINCIDE | lag>0: policy leads (FOLLOW)",
    x = "Lag k (quarters)  -  corr(discourse_t, policy_{t+k})", y = "CCF"
  ) +
  theme_kjyg()
save_fig(p_ccf, "02_ccf", width = 8, height = 4.5)
log_msg("Saved outputs/figures/02_ccf.{pdf,png}")

# ------------------------------------------------------------------------------
# Figure 03 - impulse-response functions (both directions)
# ------------------------------------------------------------------------------
if (file.exists(PATHS$irf_csv)) {
  irf_out <- readr::read_csv(PATHS$irf_csv, show_col_types = FALSE) %>%
    mutate(facet = paste0(impulse, " shock  ->  ", response))

  p_irf <- ggplot(irf_out, aes(h, irf)) +
    geom_hline(yintercept = 0, colour = "grey50") +
    geom_ribbon(aes(ymin = lower, ymax = upper), alpha = 0.2, fill = "steelblue") +
    geom_line(colour = "steelblue4") +
    facet_wrap(~ facet, scales = "free_y") +
    labs(
      title    = "Impulse responses with bootstrap 95% CIs",
      subtitle = "Response that excludes 0 at lags >=1 indicates a lead-lag link in that direction.",
      x = "Horizon (quarters)", y = "Response"
    ) +
    theme_kjyg()
  save_fig(p_irf, "03_irf", width = 9, height = 4.5)
  log_msg("Saved outputs/figures/03_irf.{pdf,png}")
} else {
  log_msg("IRF estimates not found (", PATHS$irf_csv, ") - run 02_var_granger.R first; skipping IRF figure.")
}

log_msg("03_figures.R complete.")
