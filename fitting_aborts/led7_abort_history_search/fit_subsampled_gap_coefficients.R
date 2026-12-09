# Run from the repository root with Rscript and lme4.
suppressPackageStartupMessages(library(lme4))
source_dir <- "fitting_aborts/led7_abort_history_search/results/pooled_trial_led_gap_glmm"
out <- "docs/assets/results/2026-12-04"
data <- read.csv(gzfile(file.path(source_dir, "heldout_trials.csv.gz")))
data$recording <- interaction(data$animal, data$session, drop = TRUE)
data$gap <- ifelse(data$previous_LED_experienced == 1, data$LED_free_gap_s, 0)
baseline <- abort ~ previous_reward + previous_LED_experienced + previous_abort +
    intended_fix + (1 | animal) + (1 | recording)
models <- list(baseline = baseline, with_gap = update(baseline, . ~ . + gap))
rows <- list()
for (st in 7:9) {
    d <- data[data$session_type == st, ]
    set.seed(20261204 + st)
    aborts <- which(d$abort == 1)
    valid <- sample(which(d$abort == 0), length(aborts), replace = FALSE)
    d <- droplevels(d[sort(c(aborts, valid)), ])
    stopifnot(sum(d$abort) == nrow(d)/2, length(unique(d$animal)) == 6)
    for (model in names(models)) {
        fit <- glmer(models[[model]], data = d, family = binomial, nAGQ = 1,
                     control = glmerControl(optimizer = "bobyqa"))
        stopifnot(fit@optinfo$conv$opt == 0, is.null(fit@optinfo$conv$lme4$messages))
        co <- coef(summary(fit))
        beta <- co[, "Estimate"]
        se <- co[, "Std. Error"]
        rows[[paste(st, model)]] <- data.frame(session_type = st, model = model,
            trials = nrow(d), term = rownames(co), beta = beta, se = se,
            lower_95 = beta - qnorm(.975)*se, upper_95 = beta + qnorm(.975)*se,
            p = co[, "Pr(>|z|)"], row.names = NULL)
    }
}
write.csv(do.call(rbind, rows), file.path(out, "led7_subsampled_coefficients.csv"), row.names = FALSE)
