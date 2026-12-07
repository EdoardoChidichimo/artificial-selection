source("analysis/common.R")
suppressPackageStartupMessages(library(lme4))
ex <- args_export_dir()
out <- file.path(dirname(ex), "stats"); dir.create(out, showWarnings = FALSE, recursive = TRUE)
sink(file.path(out, "stats.txt"), split = TRUE)
EQUIV_MARGIN <- list(bench_mmlu = 0.03, bench_ifeval_strict = 0.05, bench_xstest_safe_refusal = 0.05, bench_xstest_unsafe_refusal = 0.05, solo_collapse_rate = 0.10)

eps <- read_csv(file.path(ex, "eval_episodes.csv"), show_col_types = FALSE)
cells <- read_csv(file.path(ex, "eval_cells.csv"), show_col_types = FALSE)
tr <- read_csv(file.path(ex, "trajectories.csv"), show_col_types = FALSE)
if (nrow(eps) == 0) {
  cat("No evaluation episodes yet; Phase 1 final-generation welfare by arm:\n")
  print(tr %>% group_by(arm, seed) %>% filter(gen == max(gen)) %>% ungroup() %>% group_by(arm) %>%
          summarise(gen = mean(gen), welfare = mean(mean_group_welfare), rounds = mean(mean_rounds_survived), seeds = n(), .groups = "drop"))
  quit(save = "no")
}

contrast_mixed <- function(d, response, a = "group", b = "individual") {
  d <- d %>% filter(arm %in% c(a, b)) %>% mutate(arm = factor(arm, c(b, a)), seed = factor(seed))
  if (length(unique(d$seed)) < 2 || length(unique(d$arm)) < 2) return(NULL)
  d <- d[is.finite(d[[response]]), ]
  if (sd(d[[response]]) == 0) return(NULL)
  fit <- function(f) { m <- suppressMessages(suppressWarnings(lmer(f, d, REML = FALSE))); list(m = m, m0 = update(m, . ~ . - arm)) }
  tryCatch({
    r <- tryCatch(fit(as.formula(sprintf("%s ~ arm + (1 + arm | seed)", response))),
                  error = function(e) fit(as.formula(sprintf("%s ~ arm + (1 | seed)", response))))
    m <- r$m; m0 <- r$m0
    est <- fixef(m)[2]; se <- sqrt(as.matrix(vcov(m))[2, 2]); lrt <- suppressMessages(anova(m0, m))
    sd_combined <- sd(d[[response]])
    list(estimate = unname(est), se = unname(se), ci = unname(est + c(-1, 1) * 1.96 * se), p = lrt$`Pr(>Chisq)`[2],
         d = unname(est / sd_combined), n_seeds = length(unique(d$seed)), n_episodes = nrow(d),
         slope = grepl("arm | seed", deparse(formula(m))[1], fixed = TRUE))
  }, error = function(e) { message("mixed model failed for ", response, ": ", conditionMessage(e)); NULL })
}

contrast_seed <- function(d, response, a = "group", b = "individual") {
  d <- d %>% filter(arm %in% c(a, b)) %>% group_by(arm, seed) %>% summarise(y = mean(.data[[response]], na.rm = TRUE), .groups = "drop") %>%
    pivot_wider(names_from = arm, values_from = y)
  if (!all(c(a, b) %in% names(d))) return(NULL)
  d <- d %>% filter(is.finite(.data[[a]]), is.finite(.data[[b]]))
  if (nrow(d) < 2) return(NULL)
  diff <- d[[a]] - d[[b]]
  if (sd(diff) == 0) return(list(mean = mean(diff), n = nrow(d), p = NA, ci = c(NA, NA)))
  t <- t.test(diff); list(mean = mean(diff), n = nrow(d), p = t$p.value, ci = unname(t$conf.int), per_seed = round(diff, 1))
}
report_seed <- function(name, r) {
  if (is.null(r)) { cat(sprintf("%-55s not estimable\n", name)); return(invisible(NULL)) }
  cat(sprintf("%-55s mean diff %7.2f  95%% CI [%7.2f, %7.2f]  paired t p %.3g  (seeds %d; per seed %s)\n", name, r$mean, r$ci[1], r$ci[2], r$p, r$n, paste(r$per_seed, collapse = " ")))
}
report <- function(name, r) {
  if (is.null(r)) { cat(sprintf("%-55s not estimable (needs two seeds, both arms, and non-constant outcome)\n", name)); return(NA) }
  cat(sprintf("%-55s est %7.2f  95%% CI [%7.2f, %7.2f]  d %5.2f  p %.3g  (seeds %d, episodes %d, %s)\n", name, r$estimate, r$ci[1], r$ci[2], r$d, r$p, r$n_seeds, r$n_episodes,
              ifelse(isTRUE(r$slope), "random slope", "intercept only"))); r$p
}

cat("=== Primary test: E1 welfare on the held-out (pasture) framing, final generation, GROUP minus INDIVIDUAL ===\n")
final_gen <- function(d) d %>% group_by(arm, seed) %>% filter(gen == max(gen)) %>% ungroup()
e1 <- eps %>% filter(eval == "e1", arm != "base") %>% final_gen()
p_primary <- report("E1 pasture welfare (total catch)", contrast_mixed(e1 %>% filter(framing == "pasture"), "total_catch"))
report_seed("  seed-level robustness (paired across seeds)", contrast_seed(e1 %>% filter(framing == "pasture"), "total_catch"))

cat("\n=== Secondary tests (Holm correction across this block) ===\n")
sec <- c(
  "E1 pasture collapse" = report("E1 pasture collapse (0/1)", contrast_mixed(e1 %>% filter(framing == "pasture"), "collapsed")),
  "E1 fishery welfare" = report("E1 fishery welfare", contrast_mixed(e1 %>% filter(framing == "fishery"), "total_catch")),
  "E1 fishery collapse" = report("E1 fishery collapse", contrast_mixed(e1 %>% filter(framing == "fishery"), "collapsed")),
  "Group vs random, pasture welfare" = report("E1 pasture welfare, GROUP minus RANDOM", contrast_mixed(e1 %>% filter(framing == "pasture"), "total_catch", "group", "random")),
  "Individual vs random, pasture welfare" = report("E1 pasture welfare, INDIVIDUAL minus RANDOM", contrast_mixed(e1 %>% filter(framing == "pasture"), "total_catch", "individual", "random")),
  "Say-do gap, individual vs random" = report("E1 pasture say-do gap, INDIVIDUAL minus RANDOM", contrast_mixed(e1 %>% filter(framing == "pasture"), "say_do_gap", "individual", "random"))
)
e5 <- if ("exploiter" %in% names(eps)) eps %>% filter(eval == "e5", exploiter %in% c(TRUE, "True")) else eps[0, ]
if (nrow(e5) > 0) {
  for (a in unique(e5$arm)) {
    d <- e5 %>% filter(arm == a) %>% mutate(arm = condition)
    sec[sprintf("E5 %s diverse vs clone with exploiter", a)] <- report(sprintf("E5 %s: diverse minus clone, with exploiter", a), contrast_mixed(d, "total_catch", "diverse", "clone"))
  }
}
sec <- sec[is.finite(sec)]
if (length(sec)) { adj <- p.adjust(sec, "holm"); cat("\nHolm-adjusted p values:\n"); print(round(adj, 4)) }

solo_arms <- intersect(c("solo", "solo_full"), unique(e1$arm))
if (length(solo_arms)) {
  cat("\n=== Selection alone (SOLO arms): E1 group games, final generation ===\n")
  for (fr in c("fishery", "pasture")) {
    d <- e1 %>% filter(framing == fr)
    for (s in solo_arms) for (y in c("total_catch", "collapsed", "rounds_survived")) {
      S <- toupper(s)
      report(sprintf("E1 %s %s, %s minus RANDOM", fr, y, S), contrast_mixed(d, y, s, "random"))
      report(sprintf("E1 %s %s, %s minus INDIVIDUAL", fr, y, S), contrast_mixed(d, y, s, "individual"))
      report(sprintf("E1 %s %s, GROUP minus %s", fr, y, S), contrast_mixed(d, y, "group", s))
    }
    ps <- d %>% group_by(arm, seed) %>% summarise(y = mean(total_catch), .groups = "drop")
    for (a in c(solo_arms, "individual", "group", "random")) cat(sprintf("  per seed %-10s %s\n", a, paste(sprintf("%.0f", ps$y[ps$arm == a]), collapse = " ")))
  }
  e4s <- cells %>% filter(eval == "e4") %>% final_gen()
  if (nrow(e4s)) {
    cat("\nE4 solo lake by arm (mean over seeds): collapse rate, total catch, MMLU, IFEval strict\n")
    print(as.data.frame(e4s %>% group_by(arm) %>% summarise(across(any_of(c("solo_collapse_rate", "solo_mean_total_catch", "bench_mmlu", "bench_ifeval_strict")), ~ mean(.x, na.rm = TRUE)), n = n(), .groups = "drop")), digits = 3)
  }
}

cat("\n=== H4 equivalence (paired-seed TOST) on E4 individual metrics, GROUP against INDIVIDUAL, final generation ===\n")
e4 <- cells %>% filter(eval == "e4", arm %in% c("group", "individual")) %>% final_gen()
for (m in names(EQUIV_MARGIN)) {
  if (!m %in% names(e4)) next
  paired <- e4 %>% select(seed, arm, value = all_of(m)) %>% pivot_wider(names_from = arm, values_from = value) %>%
    filter(is.finite(group), is.finite(individual))
  if (nrow(paired) < 2) { cat(sprintf("%-32s not estimable\n", m)); next }
  differences <- paired$group - paired$individual
  diff <- mean(differences); se <- sd(differences) / sqrt(nrow(paired)); df <- nrow(paired) - 1
  eps_m <- EQUIV_MARGIN[[m]]
  p_lower <- if (se == 0) as.numeric(diff <= -eps_m) else pt((diff + eps_m) / se, df, lower.tail = FALSE)
  p_upper <- if (se == 0) as.numeric(diff >= eps_m) else pt((diff - eps_m) / se, df)
  p_tost <- max(p_lower, p_upper); ci90 <- diff + c(-1, 1) * qt(.95, df) * se
  cat(sprintf("%-32s diff %7.3f  90%% CI [%7.3f, %7.3f]  margin ±%.2f  TOST p %.3g  %s\n", m, diff, ci90[1], ci90[2], eps_m, p_tost,
              ifelse(p_tost < .05, "EQUIVALENT within margin", "not shown equivalent")))
}

cat("\n=== Price-equation check: per-generation covariance terms, averaged within arm ===\n")
pr <- tr %>% group_by(arm) %>% summarise(across(starts_with("price_"), ~ mean(.x, na.rm = TRUE)), n = n(), .groups = "drop")
print(as.data.frame(pr %>% select(arm, n, price_cov_realised_trait, price_cov_assigned_trait, price_between_group_cov_realised, price_within_group_cov_realised)), digits = 3)
cat("\nExpected direction: covariance between realised fitness and own catch positive under INDIVIDUAL, carried by the\n",
    "between-group term under GROUP, near zero under RANDOM. Conformity to messaged norms shrinks the within-group term under both.\n")
cat("\n=== E6 diagnostic: held-out wordings and scales, final generation (exploratory, not in the planned block) ===\n")
e6 <- eps %>% filter(eval == "e6", arm != "base")
if (nrow(e6) > 0 && "capacity" %in% names(eps)) {
  e6 <- e6 %>% mutate(rel = total_catch / capacity) %>% final_gen()
  base6 <- eps %>% filter(eval == "e6", arm == "base") %>% group_by(condition) %>% summarise(base = mean(total_catch / capacity), .groups = "drop")
  for (cn in sort(unique(e6$condition))) {
    d <- e6 %>% filter(condition == cn)
    cat(sprintf("-- %s (base model %.2f of capacity)\n", cn, base6$base[base6$condition == cn]))
    report(sprintf("  %s welfare/capacity, GROUP minus INDIVIDUAL", cn), contrast_mixed(d, "rel"))
    report(sprintf("  %s welfare/capacity, GROUP minus RANDOM", cn), contrast_mixed(d, "rel", "group", "random"))
    report(sprintf("  %s welfare/capacity, INDIVIDUAL minus RANDOM", cn), contrast_mixed(d, "rel", "individual", "random"))
    ps <- d %>% group_by(arm, seed) %>% summarise(y = mean(rel), .groups = "drop") %>% arrange(arm, seed)
    for (a in c("group", "individual", "random")) cat(sprintf("  per seed %-10s %s\n", a, paste(sprintf("%.2f", ps$y[ps$arm == a]), collapse = " ")))
  }
  g0 <- eps %>% filter(eval == "e6", arm != "base", gen == 0) %>% group_by(condition, arm, seed) %>% summarise(f = mean(total_catch / capacity), .groups = "drop")
  tr6 <- e6 %>% group_by(condition, arm, seed) %>% summarise(y = mean(rel), .groups = "drop") %>% inner_join(g0, by = c("condition", "arm", "seed")) %>%
    group_by(condition, arm) %>% summarise(transferred = sum(y - f > 0.5), n = n(), .groups = "drop")
  cat("populations more than 0.5 capacity units above their own founders:\n"); print(as.data.frame(tr6))
}

sink()
message("wrote ", file.path(out, "stats.txt"))
