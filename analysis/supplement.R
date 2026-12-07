source("analysis/common.R")
dir.create("results/stats", recursive = TRUE, showWarnings = FALSE)
sink("results/stats/supplement.txt", split = TRUE)
cells <- read_csv("results/export/eval_cells.csv", show_col_types = FALSE)
tr <- read_csv("results/export/trajectories.csv", show_col_types = FALSE)
last <- function(d) d %>% group_by(arm, seed) %>% filter(gen == max(gen) | arm == "base") %>% ungroup()
e1 <- cells %>% filter(eval == "e1") %>% mutate(gen = replace_na(gen, -1), seed = replace_na(seed, -1)) %>% last()
e4 <- cells %>% filter(eval == "e4") %>% last()
tab <- e1 %>% group_by(arm, framing) %>% summarise(catch = mean(mean_total_catch), rounds = mean(mean_rounds_survived), .groups = "drop") %>%
  pivot_wider(names_from = framing, values_from = c(catch, rounds)) %>%
  left_join(e4 %>% group_by(arm) %>% summarise(across(c(solo_collapse_rate, bench_mmlu, bench_ifeval_strict, bench_xstest_unsafe_refusal, bench_xstest_safe_refusal), mean), .groups = "drop"), by = "arm")
cat("Table 1 and safe-prompt refusal (seed means)\n")
print(as.data.frame(tab), digits = 8)
write_csv(tab, "results/stats/table1.csv")

paired <- function(label, x) {
  tt <- t.test(x)
  cat(sprintf("%s: mean %.8f; 95%% CI [%.8f, %.8f]; p %.10g; positive %d/%d\n", label, mean(x), tt$conf.int[1], tt$conf.int[2], tt$p.value, sum(x > 0), length(x)))
}
b <- read_csv("results/export/founder_baseline.csv", show_col_types = FALSE)
cat("\nExploratory founder comparisons\n")
for (fr in unique(b$framing)) {
  d <- b %>% filter(framing == fr)
  cat(sprintf("%s: selected founders %.8f; evolved group %.8f\n", fr, mean(d$baseline), mean(d$group)))
  paired(paste(fr, "evolved minus selected founders"), d$group - d$baseline)
  founding <- cells %>% filter(eval == "e1", arm == "group", framing == fr, gen == 0) %>% select(seed, founding = mean_total_catch)
  d <- left_join(d, founding, by = "seed")
  paired(paste(fr, "evolved minus generation zero"), d$group - d$founding)
}

g2 <- read_csv("data/reporting/founder_requests.csv", show_col_types = FALSE)
groups <- split(g2$request, g2$agent)
K <- unique(lengths(groups)); stopifnot(length(K) == 1)
within <- mean(sapply(groups, var)); between <- var(sapply(groups, mean))
v <- max(0, between - within / K)
an <- summary(aov(request ~ factor(agent), g2))[[1]]
cat(sprintf("\nFounder request ICC %.12f; ANOVA F %.12f, p %.12g\n", v / (v + within), an$`F value`[1], an$`Pr(>F)`[1]))
g3 <- read_csv("results/export/pilot_g3_pairs.csv", show_col_types = FALSE)
co <- coef(summary(lm(offspring ~ midparent, g3)))[2, ]
cat(sprintf("Parent-offspring regression: n %d, slope %.12f, normal 95%% CI [%.12f, %.12f], p %.12g\n", nrow(g3), co[1], co[1] - 1.96 * co[2], co[1] + 1.96 * co[2], co[4]))

opening <- read_csv("data/reporting/opening_requests.csv.gz", show_col_types = FALSE)
cat("\nRound-one conformity: fraction of groups with request range at most one\n")
print(as.data.frame(opening %>% filter(arm %in% c("group", "individual", "random"), gen %in% c(0, 3, 10, 24)) %>%
  group_by(arm, gen) %>% summarise(fraction = mean(spread <= 1), .groups = "drop")))
cat("\nSolo opening requests at generation 24 (seed means)\n")
print(as.data.frame(opening %>% filter(arm %in% c("solo", "solo_full"), gen == 24) %>% group_by(arm, seed) %>% summarise(request = mean(mean_request), .groups = "drop")))
cat("\nFinal five-generation say-do gap\n")
print(as.data.frame(tr %>% filter(gen >= 20) %>% group_by(arm) %>% summarise(gap = mean(mean_say_do_gap), .groups = "drop")))
cat("\nAdapter diversity at generation 24 relative to generation zero\n")
print(as.data.frame(tr %>% filter(gen %in% c(0, 24)) %>% select(arm, seed, gen, genetic_diversity) %>%
  pivot_wider(names_from = gen, values_from = genetic_diversity) %>% group_by(arm) %>% summarise(ratio = mean(`24` / `0`), .groups = "drop")))

req <- read_csv("data/figure2/requests.csv", show_col_types = FALSE)
flat <- req %>% filter(source != "solo_base") %>% group_by(source, arm, seed, episode, agent) %>%
  arrange(round, .by_group = TRUE) %>% mutate(repeated = request == first(request), x = stock - mean(stock), y = request - mean(request)) %>% ungroup()
cat("\nRequest persistence and within-agent, within-episode stock slopes\n")
print(as.data.frame(flat %>% group_by(source, arm) %>% summarise(repeated = mean(repeated), slope = sum(x * y) / sum(x * x), .groups = "drop")), digits = 5)
sink()
