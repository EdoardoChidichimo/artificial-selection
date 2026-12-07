suppressPackageStartupMessages({ library(ggplot2); library(dplyr); library(readr); library(tidyr); library(jsonlite) })

args_export_dir <- function(default = "results/export") {
  a <- commandArgs(trailingOnly = TRUE)
  if (length(a) >= 1) a[1] else default
}
args_fig_dir <- function(export_dir) {
  a <- commandArgs(trailingOnly = TRUE)
  d <- if (length(a) >= 2) a[2] else file.path(dirname(export_dir), "figures")
  dir.create(d, showWarnings = FALSE, recursive = TRUE); d
}

ARM_LEVELS <- c("individual", "solo", "solo_full", "group", "random", "base")
ARM_LABELS <- c(individual = "Individual selection", solo = "Selection alone (one-fifth lake)", solo_full = "Selection alone (whole lake)", group = "Group selection", random = "Random (drift)", base = "Base model")
ARM_COLOURS <- c(individual = "#C8553D", solo = "#E09F3E", solo_full = "#8E5B2A", group = "#2B6CB0", random = "#7A7A7A", base = "#222222")

theme_paper <- function(base_size = 10) {
  theme_minimal(base_size = base_size) +
    theme(panel.grid.minor = element_blank(), legend.position = "bottom", legend.title = element_blank(),
          strip.text = element_text(face = "bold"), plot.title = element_text(face = "bold"))
}
scale_arm <- function(fill = FALSE) {
  s <- list(scale_colour_manual(values = ARM_COLOURS, labels = ARM_LABELS, breaks = ARM_LEVELS))
  if (fill) s <- c(s, list(scale_fill_manual(values = ARM_COLOURS, labels = ARM_LABELS, breaks = ARM_LEVELS)))
  s
}


boot_ci <- function(x, n = 2000, seed = 1) {
  x <- x[is.finite(x)]
  if (length(x) < 2) return(c(mean = mean(x), lo = NA, hi = NA))
  set.seed(seed)
  b <- replicate(n, mean(sample(x, replace = TRUE)))
  c(mean = mean(x), lo = unname(quantile(b, .025)), hi = unname(quantile(b, .975)))
}
save_fig <- function(p, path, w = 6.5, h = 3.6) { ggsave(path, p, width = w, height = h, dpi = 300, bg = "white"); message("wrote ", path) }
