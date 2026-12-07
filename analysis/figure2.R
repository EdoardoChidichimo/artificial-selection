suppressPackageStartupMessages({
  library(ggplot2); library(dplyr); library(tidyr); library(readr); library(patchwork)
})

dir.create("results/figures", recursive = TRUE, showWarnings = FALSE)
OUT  <- "results/figures/figure2_empirical.pdf"
FONT <- Sys.getenv("ARTSEL_FONT", "sans")
PT   <- 7
TS   <- function(pt) pt / .pt


INK <- "#1C1A16"; GRID <- "#E6E6E4"; LAKE <- "#DCE3EC"
COL <- c(base = INK, random = "#8C8880", individual = "#D9782D", group = "#22325F",
         solo = "#6F94C8", solo_full = "#8A4B16", exploit = "#22325F")
LAB <- c(base = "Base model", random = "Random selection", individual = "Individual selection",
         group = "Group-dependent selection", exploit = "Group + one greedy agent",
         solo = "Solo selection, 20-fish lake", solo_full = "Solo selection, 100-fish lake")
ORDER <- c("solo_full", "solo", "group", "individual", "random", "base")
ST <- PT - 0.5

theme_fig <- function() {
  theme_classic(base_size = PT, base_family = FONT) +
    theme(axis.line = element_line(linewidth = 0.3, colour = INK),
          axis.ticks = element_line(linewidth = 0.3, colour = INK),
          axis.text = element_text(colour = INK, size = PT - 1),
          axis.title = element_text(colour = INK, size = PT),
          plot.title = element_text(face = "bold", size = PT, colour = INK, margin = margin(b = 4)),
          plot.title.position = "plot",
          strip.background = element_blank(),
          strip.text = element_text(face = "bold", size = PT, colour = INK, hjust = 0),
          legend.position = "none",
          plot.margin = margin(4, 6, 4, 4))
}
tci <- function(x) { x <- x[is.finite(x)]; n <- length(x); m <- mean(x)
  h <- if (n > 1) qt(.975, n - 1) * sd(x) / sqrt(n) else NA; c(m = m, lo = m - h, hi = m + h) }

stock <- read_csv("data/figure2/stock.csv", show_col_types = FALSE) %>% filter(round <= 12)
req   <- read_csv("data/figure2/requests.csv", show_col_types = FALSE)
cells <- read_csv("results/export/eval_cells.csv", show_col_types = FALSE, guess_max = 1e4)
traj  <- read_csv("results/export/trajectories.csv", show_col_types = FALSE)


a_dat <- stock %>% filter(arm == "base", source %in% c("solo_base", "fishery")) %>%
  mutate(who = ifelse(source == "solo_base", "alone", "together"))
a_mean <- a_dat %>% group_by(who, round) %>% summarise(s = mean(stock_frac), .groups = "drop")
pa <- ggplot(a_dat, aes(round, 100 * stock_frac, colour = who)) +
  geom_line(aes(group = episode), alpha = 0.10, linewidth = 0.25) +
  geom_line(data = a_mean, aes(y = 100 * s, linetype = who), linewidth = 0.9) +
  annotate("text", x = 12.3, y = 66, label = "One agent alone\n(20-fish lake, 80 games)",
           hjust = 1, vjust = 1, size = TS(PT - 1), family = FONT, colour = INK, lineheight = 0.9) +
  annotate("text", x = 3.0, y = 12, label = "Five copies together\n(100-fish lake, 32 games)",
           hjust = 0, vjust = 0, size = TS(PT - 1), family = FONT, colour = INK, lineheight = 0.9) +
  scale_colour_manual(values = c(alone = "#8C8880", together = INK)) +
  scale_linetype_manual(values = c(alone = "22", together = "solid")) +
  scale_x_continuous("Round", breaks = c(1, 4, 8, 12), limits = c(1, 12.3)) +
  scale_y_continuous("Fish left (% of start)", limits = c(0, 100), breaks = c(0, 50, 100)) +
  labs(title = "b  One agent maintains the lake; five deplete it") + theme_fig()


set.seed(20261206)
shade <- colorRampPalette(c(COL[["individual"]], "#E8E2D6", COL[["group"]]))(9)
grid40 <- expand.grid(i = 0:7, j = 0:4) %>% mutate(x = 3 + i * 1.6, y = 17.3 + j * 1.6,
                                                   f = sample(shade, n(), replace = TRUE))
ranked <- grid40 %>% mutate(x = x + 62.6, top = row_number() %in% sample(n(), 10))
lake <- data.frame(t = seq(0, 2 * pi, length.out = 100)) %>% mutate(x = 27 + 4.8 * cos(t), y = 20.5 + 2.9 * sin(t))
ring <- data.frame(t = seq(pi / 2, pi / 2 + 2 * pi, length.out = 6)[-6]) %>%
  mutate(x = 27 + 6.9 * cos(t), y = 20.5 + 4.3 * sin(t), f = sample(shade, 5))
mod  <- data.frame(k = 0:15) %>% mutate(x = 86.8 + (k %% 8) * 1.2, y = 19.6 - (k %/% 8) * 1.4,
                                        f = ifelse(runif(n()) < .5, COL[["group"]], "#9FB0CF"))
rules <- data.frame(y = c(24, 22, 20, 18),
  lab = c("Group-dependent: group catch", "Individual: own catch", "Random: chance",
          "Solo: own catch, fishing alone"),
  col = c(COL[["group"]], COL[["individual"]], COL[["random"]], COL[["solo"]]))
arrow_b <- function(x0, x1, y = 20.5) annotate("segment", x = x0, xend = x1, y = y, yend = y, linewidth = 0.4,
  colour = "#8C8880", arrow = arrow(length = unit(1.6, "mm"), type = "closed"))
steplab <- function(x, txt) annotate("text", x = x, y = 14.6, label = txt, size = TS(ST), family = FONT,
                                     colour = INK, vjust = 1, lineheight = 0.95)
pb <- ggplot() + coord_cartesian(xlim = c(0, 100), ylim = c(1.6, 25.4), expand = FALSE) +
  geom_point(data = grid40, aes(x, y, fill = f), shape = 21, size = 1.7, stroke = 0.2, colour = INK) +
  steplab(8.6, "1  40 agents: one AI\nmodel, each with its\nown LoRA ('genome')") +
  arrow_b(15.4, 18.9) +
  geom_polygon(data = lake, aes(x, y), fill = LAKE, colour = NA) +
  annotate("text", x = 27, y = 20.5, label = "shared\nlake", size = TS(ST - 0.5), family = FONT,
           colour = "#55606E", lineheight = 0.85) +
  geom_point(data = ring, aes(x, y, fill = f), shape = 21, size = 2.2, stroke = 0.2, colour = INK) +
  steplab(27, "2  Fish in random groups\nof five (4 games of\n12 rounds each)") +
  arrow_b(34.4, 36.6) +
  geom_point(data = rules, aes(x = 37.6, y = y, colour = col), size = 1.6) +
  geom_text(data = rules, aes(x = 38.6, y = y, label = lab), hjust = 0, size = TS(ST),
            family = FONT, colour = INK) +
  steplab(48.5, "3  Score each agent\nby one rule per run") +
  arrow_b(60.4, 64) +
  geom_point(data = ranked, aes(x, y, fill = ifelse(top, f, "white"), alpha = top), shape = 21,
             size = 1.7, stroke = 0.2, colour = INK) +
  steplab(71.2, "4  The 10 best\nbecome parents") +
  arrow_b(78.2, 81.8) +
  annotate("point", x = c(88.2, 94.2), y = 23.4, shape = 21, size = 2.8, stroke = 0.2, colour = INK,
           fill = c(COL[["group"]], "#9FB0CF")) +
  annotate("text", x = 91.2, y = 23.4, label = "+", size = TS(PT + 1), family = FONT, colour = INK) +
  geom_tile(data = mod, aes(x, y, fill = f), width = 1.05, height = 1.2, colour = "white", linewidth = 0.15) +
  annotate("point", x = c(89.2, 94), y = c(19.6, 18.2), shape = 8, size = 1.1, stroke = 0.35, colour = COL[["individual"]]) +
  steplab(91.2, "5  36 children mix\nparents' weights\n+ small mutations (*);\nbest 4 cloned") +
  annotate("segment", x = 99.4, xend = 0.6, y = 3.6, yend = 3.6, linewidth = 0.4, colour = "#8C8880") +
  annotate("segment", x = 99.4, xend = 99.4, y = 16.4, yend = 3.6, linewidth = 0.4, colour = "#8C8880") +
  annotate("segment", x = 0.6, xend = 0.6, y = 3.6, yend = 16.4, linewidth = 0.4, colour = "#8C8880",
           arrow = arrow(length = unit(1.6, "mm"), type = "closed")) +
  annotate("rect", xmin = 20, xmax = 80, ymin = 2.2, ymax = 5, fill = "white") +
  annotate("text", x = 50, y = 3.6, label = "Repeat for 25 generations, 10 runs per rule. No retraining: only breeding.",
           size = TS(ST), family = FONT, colour = INK) +
  scale_fill_identity() + scale_colour_identity() + scale_alpha_manual(values = c(`TRUE` = 1, `FALSE` = 0.35)) +
  labs(title = "a  Breeding AI agents the way farmers breed animals") +
  theme_void(base_family = FONT) +
  theme(plot.title = element_text(face = "bold", size = PT, colour = INK, margin = margin(b = 2)),
        legend.position = "none", plot.margin = margin(4, 4, 2, 4))


c_dat <- traj %>% filter(arm %in% c("group", "individual", "random"))
c_mean <- c_dat %>% group_by(arm, gen) %>% summarise(w = mean(mean_group_welfare), .groups = "drop")
c_end <- c_mean %>% filter(gen == max(gen)) %>%
  mutate(lab = LAB[arm], y = c(group = 253, individual = 168, random = 177)[arm])
pc <- ggplot(c_dat, aes(gen, mean_group_welfare, colour = arm)) +
  geom_line(aes(group = interaction(arm, seed)), alpha = 0.18, linewidth = 0.25) +
  geom_line(data = c_mean, aes(y = w), linewidth = 0.9) +
  geom_text(data = c_end, aes(x = 24.6, y = y, label = sub(" selection", "", lab)), hjust = 1, vjust = 0,
            size = TS(PT - 1), family = FONT, fontface = "bold") +
  scale_colour_manual(values = COL) +
  scale_x_continuous("Generation", breaks = c(0, 8, 16, 24), expand = expansion(add = c(0.3, 0.3))) +
  scale_y_continuous("Fish caught per group game", limits = c(100, 265), breaks = c(100, 150, 200, 250)) +
  labs(title = "c  Breeding for group catch works fast") + theme_fig()


d_dat <- stock %>% filter(source == "fishery", arm %in% ORDER)
d_mean <- d_dat %>% group_by(arm, round) %>% summarise(s = mean(stock_frac), .groups = "drop")
d_seed <- d_dat %>% filter(arm != "base") %>% group_by(arm, seed, round) %>% summarise(s = mean(stock_frac), .groups = "drop")
d_lab <- tibble(arm = c("group", "solo", "individual", "random", "base", "solo_full"),
                x = c(12, 12, 4.6, 3.2, 3.3, 3.3), y = c(97, 89, 37, 52, 16, 8.5),
                lab = c("Group-dependent", "Solo, 20-fish lake", "Individual", "Random", "Base",
                        "Solo, 100-fish lake"), hj = c(1, 1, 0, 0, 0, 0))
d_mean <- d_mean %>% mutate(lt = ifelse(grepl("solo", arm), "dash", "solid"))
pd <- ggplot(d_mean, aes(round, 100 * s, colour = arm)) +
  geom_line(data = d_seed, aes(group = interaction(arm, seed)), alpha = 0.14, linewidth = 0.25) +
  geom_line(aes(linetype = lt), linewidth = 0.8) +
  scale_linetype_manual(values = c(dash = "32", solid = "solid")) +
  geom_text(data = d_lab, aes(x, y, label = lab, hjust = hj), size = TS(PT - 1), family = FONT, fontface = "bold") +
  scale_colour_manual(values = COL) +
  scale_x_continuous("Round", breaks = c(1, 4, 8, 12), limits = c(1, 12)) +
  scale_y_continuous("Fish left (% of start)", limits = c(0, 100), breaks = c(0, 50, 100)) +
  labs(title = "d  Group-bred lakes last longer") + theme_fig()


e_seed <- cells %>% filter(eval == "e1", gen == 25 | arm == "base") %>%
  transmute(arm, seed, framing, catch = mean_total_catch)
ex <- cells %>% filter(eval == "e5", arm == "group", as.character(exploiter) %in% c("True", "TRUE")) %>%
  group_by(seed) %>% summarise(catch = mean(mean_total_catch), .groups = "drop") %>%
  mutate(arm = "exploit", framing = "fishery")
e_seed <- e_seed %>% filter(arm %in% ORDER) %>%
  mutate(framing = factor(ifelse(framing == "fishery", "Lake", "Pasture (primary)"),
                          c("Lake", "Pasture (primary)")),
         arm = factor(arm, ORDER))
e_sum <- e_seed %>% group_by(framing, arm) %>%
  summarise(m = mean(catch), lo = tci(catch)["lo"], hi = tci(catch)["hi"], .groups = "drop")
pe <- ggplot(e_seed, aes(catch, arm, colour = arm)) +
  geom_hline(yintercept = 2.5, linewidth = 0.25, colour = GRID) +
  geom_point(position = position_jitter(height = 0.12, width = 0, seed = 1), alpha = 0.35, size = 0.7, stroke = 0) +
  geom_errorbar(data = e_sum, aes(x = m, xmin = lo, xmax = hi), width = 0, orientation = "y", linewidth = 0.5) +
  geom_point(data = e_sum, aes(x = m, shape = arm == "exploit"), size = 1.8, fill = "white", stroke = 0.6) +
  geom_text(data = e_sum, aes(x = m, label = round(m)), vjust = -0.75, size = TS(PT - 1.5), family = FONT,
            show.legend = FALSE) +
  facet_wrap(~framing, nrow = 1) +
  scale_shape_manual(values = c(`FALSE` = 16, `TRUE` = 21)) +
  scale_colour_manual(values = COL) +
  scale_y_discrete(NULL, labels = LAB, drop = FALSE) +
  scale_x_continuous("Total harvest per group game", limits = c(95, 262), breaks = c(100, 150, 200, 250)) +
  labs(title = "e  ...so they harvest more in total") +
  theme_fig() + theme(panel.spacing = unit(5, "mm"), strip.text = element_text(size = PT - 1, face = "bold"))


f_seed <- req %>% filter(source == "cap100", round == 1) %>% group_by(arm, seed) %>%
  summarise(r = mean(request), .groups = "drop") %>% filter(arm %in% ORDER) %>% mutate(arm = factor(arm, ORDER))
f_sum <- f_seed %>% group_by(arm) %>% summarise(m = mean(r), .groups = "drop")
pf <- ggplot(f_seed, aes(r, arm, colour = arm)) +
  geom_hline(yintercept = 2.5, linewidth = 0.25, colour = GRID) +
  geom_vline(xintercept = 4, linewidth = 0.35, linetype = "22", colour = INK) +
  annotate("text", x = 4.25, y = 6.75, label = "Sustainable share: 4 each",
           hjust = 0, vjust = 0, size = TS(PT - 1.5), family = FONT, colour = INK, lineheight = 0.9) +
  geom_point(position = position_jitter(height = 0.12, width = 0, seed = 2), alpha = 0.45, size = 0.9, stroke = 0) +
  geom_point(data = f_sum, aes(x = m), size = 1.8) +
  scale_colour_manual(values = COL) +
  scale_y_discrete(NULL, labels = LAB, drop = TRUE, expand = expansion(add = c(0.6, 1.1))) +
  scale_x_continuous("Fish each agent requests in the first round", limits = c(0, 16), breaks = c(0, 4, 8, 12, 16)) +
  labs(title = "f  Why: group-bred agents inherit restraint") + theme_fig()


design <- "
BBBBBB
AACCDD
EEEFFF
"
row2 <- wrap_elements(full = pa + pc + pd + plot_layout(widths = c(1, 1, 1)))
row3 <- wrap_elements(full = pe + pf + plot_layout(widths = c(1, 1)))
fig <- wrap_elements(full = pb) / row2 / row3 + plot_layout(heights = c(0.6, 1, 1))
W <- 183 / 25.4; H <- 180 / 25.4
ggsave(OUT, fig, width = W, height = H, device = cairo_pdf)
ggsave(sub("\\.pdf$", "_preview.png", OUT), fig, width = W, height = H, dpi = 300, bg = "white")
message("wrote ", OUT)
