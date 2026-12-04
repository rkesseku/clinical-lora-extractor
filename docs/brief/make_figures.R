# Reproducible figures for the project brief. Reads docs/results/metrics.json.
# Run from the repository root:  Rscript docs/brief/make_figures.R

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
})

args <- commandArgs(trailingOnly = FALSE)
HERE <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
source(file.path(HERE, "theme_brief.R"))
M <- fromJSON(file.path(HERE, "..", "results", "metrics.json"), simplifyVector = FALSE)
OUT <- file.path(HERE, "figures")
dir.create(OUT, showWarnings = FALSE)

# Figures are saved at the width they print at in the brief (text column 6.5 in times the
# qmd width= percentage), so the type in the PNG prints at its nominal size.
TEXTW <- 6.5
S <- M$systems
BASE <- "base few-shot (k=3)"; LORA <- "LoRA fine-tuned (0-shot)"
SYS_LAB <- c("Base, few-shot (k=3)", "LoRA, 0-shot")
SYS_COL <- c(BRIEF_PAL[["slate"]], BRIEF_HILITE); names(SYS_COL) <- SYS_LAB
TYPES <- c("chemicals", "diseases", "overall")
MODES <- c("strict", "relaxed")
MODE_LAB <- c(strict = "Strict match", relaxed = "Relaxed match")

ent <- do.call(rbind, lapply(seq_along(c(BASE, LORA)), function(i) {
  sysn <- c(BASE, LORA)[i]
  do.call(rbind, lapply(MODES, function(m) do.call(rbind, lapply(TYPES, function(t) {
    e <- S[[sysn]]$entity[[m]][[t]]
    data.frame(system = SYS_LAB[i], mode = MODE_LAB[[m]], type = t,
               precision = e$precision$value, recall = e$recall$value,
               f1 = e$f1$value, f1_lo = e$f1$lo, f1_hi = e$f1$hi)
  }))))
}))
ent$system <- factor(ent$system, levels = SYS_LAB)
ent$mode <- factor(ent$mode, levels = MODE_LAB)
ent$type <- factor(ent$type, levels = TYPES)

# 1. architecture ---------------------------------------------------------------
H <- 1.25
nodes <- data.frame(
  id = c("bc5", "data", "prompts", "train", "infer", "basefs", "lora", "parse", "metrics", "serve"),
  x  = c(1.55, 5.1, 8.5, 11.4, 5.1, 8.5, 11.4, 5.1, 8.5, 11.4),
  y  = c(5.2, 5.2, 5.2, 5.2, 3.2, 3.2, 3.2, 1.4, 1.4, 1.4),
  w  = c(2.7, 3.2, 2.4, 2.4, 3.2, 2.4, 2.4, 3.2, 2.4, 2.4),
  h  = H,
  label = c("BC5CDR\n(tner/bc5cdr, public)",
            "data.py\nspans/BIO → target JSON",
            "prompts.py\nsame instruction",
            "train.py\nLoRA r=16,\nanswer-only loss",
            "inference.py\nbatched greedy decoding\n+ latency / token log",
            "Base model\n+ 3 shots",
            "Base model\n+ LoRA adapter\n(0-shot)",
            "parsing.py\nextract → parse → repair\n→ pydantic schema",
            "metrics.py +\nevaluate.py\nstrict / relaxed F1,\nbootstrap CIs",
            "serve.py\nFastAPI /extract\nretry + repair"),
  kind = c("main", "main", "main", "main", "main", "plain", "accent", "main", "main", "main")
)
top <- function(y) y + H / 2; bot <- function(y) y - H / 2
edges <- data.frame(
  x    = c(2.9, 6.7, 9.7, 8.5,       11.4,      7.3, 6.3,       5.1,       6.7, 11.9,      11.0),
  y    = c(5.2, 5.2, 5.2, bot(5.2),  bot(5.2),  3.2, 2.4,       bot(3.2),  1.4, bot(3.2),  0.55),
  xend = c(3.5, 7.3, 10.2, 8.5,      11.4,      6.7, 6.3,       5.1,       7.3, 11.9,      11.0),
  yend = c(5.2, 5.2, 5.2, top(3.2),  top(3.2),  3.2, bot(3.2),  top(1.4),  1.4, top(1.4),  bot(1.4))
)
# elbow connectors drawn without heads; the arrowed last leg is in `edges`
elbows <- data.frame(
  g = c(1, 1, 1, 2, 2, 2),
  x = c(10.9, 10.9, 6.3, 4.3, 4.3, 11.0),
  y = c(bot(3.2), 2.4, 2.4, bot(1.4), 0.55, 0.55)
)
heads <- data.frame(x = 0.2, y = c(6.05, 3.2, 1.4),
                    label = c("Data and training", "Two systems,\none generator",
                              "Shared parsing,\nscoring and\nserving"))
p <- diagram_brief(nodes, edges, xlim = c(0, 12.8), ylim = c(0.3, 6.35), size = 2.55) +
  geom_path(data = elbows, aes(x = x, y = y, group = g), colour = "#555555", linewidth = 0.45) +
  geom_text(data = heads, aes(x = x, y = y, label = label), hjust = 0, family = BRIEF_FONT,
            fontface = "bold", colour = BRIEF_INK, size = 2.6, lineheight = 0.95)
w <- 0.85 * TEXTW
save_brief(p, file.path(OUT, "architecture.png"), width = w, height = w * 6.05 / 12.8)

# 2. precision vs recall ----------------------------------------------------------
ent$fill <- ifelse(ent$type == "diseases", "white", SYS_COL[as.character(ent$system)])
ent$size_key <- factor(ifelse(ent$type == "overall", "overall", ifelse(ent$type == "chemicals", "chemicals", "diseases (hollow)")),
                       levels = c("overall", "chemicals", "diseases (hollow)"))
p <- ggplot(ent, aes(recall, precision)) +
  geom_point(aes(colour = system, shape = system, size = size_key, fill = I(fill)), stroke = 0.9) +
  facet_wrap(~mode) +
  scale_colour_manual(values = SYS_COL) +
  scale_shape_manual(values = c(21, 22)) +
  scale_size_manual(values = c(3.4, 2.0, 2.0)) +
  scale_x_continuous(limits = c(0.15, 0.95), breaks = seq(0.2, 0.9, 0.1)) +
  scale_y_continuous(limits = c(0.4, 1.0)) +
  labs(x = "Recall", y = "Precision") +
  guides(colour = guide_legend(order = 1, override.aes = list(fill = SYS_COL, size = 2.6)),
         shape = guide_legend(order = 1),
         size = guide_legend(order = 2, override.aes = list(shape = 21, colour = "#555555",
                                                             fill = c("#555555", "#555555", "white")))) +
  theme_brief(base_size = 9.5, grid = "xy") +
  theme(legend.box = "vertical", legend.box.just = "left", legend.spacing.y = unit(0, "pt"))
w <- 0.76 * TEXTW
save_brief(p, file.path(OUT, "precision_recall.png"), width = w, height = w / 2.0)

# 3. F1 by type with CIs ----------------------------------------------------------
ent$lab_col <- ifelse(ent$system == SYS_LAB[2], "white", BRIEF_INK)
p <- ggplot(ent, aes(type, f1, fill = system)) +
  geom_col(position = position_dodge(0.78), width = 0.72) +
  geom_errorbar(aes(ymin = f1_lo, ymax = f1_hi), position = position_dodge(0.78),
                width = 0.22, linewidth = 0.4, colour = "#333333") +
  geom_text(aes(y = 0.04, label = sprintf("%.2f", f1), colour = I(lab_col)),
            position = position_dodge(0.78), vjust = 0, size = 2.6, family = BRIEF_FONT,
            fontface = "bold") +
  facet_wrap(~mode) +
  scale_fill_manual(values = SYS_COL) +
  scale_y_continuous(limits = c(0, 1), expand = expansion(mult = c(0, 0.02))) +
  labs(x = NULL, y = "F1 (95% bootstrap CI)") +
  theme_brief(base_size = 9.5)
w <- 0.78 * TEXTW
save_brief(p, file.path(OUT, "f1_by_type.png"), width = w, height = w / 2.05)

# 4. cost profile: prompt tokens, latency ------------------------------------------
cost <- data.frame(
  system = factor(rep(c("Base, few-shot", "LoRA"), 2), levels = c("Base, few-shot", "LoRA")),
  panel = factor(rep(c("Prompt tokens", "Mean latency (s)"), each = 2),
                 levels = c("Prompt tokens", "Mean latency (s)")),
  value = c(S[[BASE]]$tokens$prompt_mean, S[[LORA]]$tokens$prompt_mean,
            S[[BASE]]$latency_s$mean, S[[LORA]]$latency_s$mean)
)
cost$label <- ifelse(cost$panel == levels(cost$panel)[1], sprintf("%.0f", cost$value),
                     sprintf("%.3f", cost$value))
cost$top <- ave(cost$value, cost$panel, FUN = function(v) max(v) * 1.2)
p <- ggplot(cost, aes(system, value, fill = system)) +
  geom_col(width = 0.55) +
  geom_blank(aes(y = top)) +
  geom_text(aes(label = label), vjust = -0.4, size = 2.9, family = BRIEF_FONT, colour = BRIEF_INK) +
  facet_wrap(~panel, scales = "free_y") +
  scale_fill_manual(values = unname(SYS_COL), guide = "none") +
  scale_y_continuous(expand = expansion(mult = c(0, 0))) +
  labs(x = NULL, y = NULL) +
  theme_brief(base_size = 9.5)
w <- 0.62 * TEXTW
save_brief(p, file.path(OUT, "cost_profile.png"), width = w, height = w / 2.3)
cat("ok\n")
