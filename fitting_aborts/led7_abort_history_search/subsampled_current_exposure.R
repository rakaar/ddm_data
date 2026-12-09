suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(file.path(args[1], "design.csv"))
d$animal <- factor(d$animal)
d$recording <- interaction(d$animal, d$session, drop = TRUE)
formula <- abort ~ previous_reward + previous_LED_experienced + previous_abort +
    intended_fix + current_LED_experienced + (1 | animal) + (1 | recording)
if (length(args) >= 4 && args[4] == "factor") {
    stopifnot(all(d$previous_reward %in% 0:1), all(d$previous_abort %in% 0:1),
              all(d$previous_reward + d$previous_abort <= 1))
    d$previous_outcome <- factor(ifelse(d$previous_reward == 1, "correct",
                                 ifelse(d$previous_abort == 1, "abort", "incorrect")),
                                 levels = c("incorrect", "correct", "abort"))
    contrasts(d$previous_outcome) <- contr.treatment(levels(d$previous_outcome), base = 1)
    formula <- abort ~ previous_outcome + previous_LED_experienced + intended_fix +
        current_LED_experienced + (1 | animal) + (1 | recording)
}
if (length(args) >= 3 && args[3] == "with_gap") {
    d$gap <- ifelse(d$previous_LED_experienced == 1, d$LED_free_gap_s, 0)
    stopifnot(all(is.finite(d$gap)))
    formula <- update(formula, . ~ . + gap)
}
if (length(args) >= 5 && args[5] %in% c("assignment", "history", "history_and_gap")) {
    stopifnot(all(d$LED_trial == d$led))
    formula <- update(formula, . ~ . - current_LED_experienced + LED_trial)
    if (args[5] %in% c("history", "history_and_gap")) {
        formula <- update(formula, . ~ . + previous_outcome:LED_trial + previous_LED_experienced:LED_trial)
    }
    if (args[5] == "history_and_gap")
        formula <- update(formula, . ~ . + gap:LED_trial)
} else if (length(args) >= 5 && args[5] == "no_current_led") {
    formula <- update(formula, . ~ . - current_LED_experienced)
} else if (length(args) >= 5) {
    stopifnot(args[3] == "no_gap", args[4] == "factor", all(d$session_type == 8),
              args[5] %in% c("without_intended_fix", "with_intended_fix"))
    formula <- update(formula, . ~ . - previous_LED_experienced)
    if (args[5] == "without_intended_fix")
        formula <- update(formula, . ~ . - intended_fix)
}

fit_type <- function(st) {
    rows <- droplevels(d[d$session_type == st, ])
    estimates <- list()
    for (k in 1:6) {
        if (k <= 5) {
            train <- rows[rows[[paste0("subsample_fold_", k)]] == 1, ]
            test <- rows[rows$fold == k, ]
            stopifnot(all(train$fold != k & train$previous_scored_fold != k),
                      all(test$recording %in% train$recording))
        } else {
            # Same full-data coefficient subsample as fit_subsampled_gap_coefficients.R.
            set.seed(20261204 + st)
            aborts <- which(rows$abort == 1)
            valids <- sample(which(rows$abort == 0), length(aborts), replace = FALSE)
            train <- rows[sort(c(aborts, valids)), ]
        }
        stopifnot(sum(train$abort) == nrow(train)/2, length(unique(train$animal)) == 6)
        fit <- glmer(formula, data = train, family = binomial, nAGQ = 1,
                     control = glmerControl(optimizer = "bobyqa"))
        stopifnot(fit@optinfo$conv$opt == 0, is.null(fit@optinfo$conv$lme4$messages))
        co <- coef(summary(fit))
        estimates[[k]] <- data.frame(session_type = st, fit = if (k == 6) "full" else paste0("fold_", k),
                                     trials = nrow(train), term = rownames(co), beta = co[,1], se = co[,2],
                                     p = co[,4], row.names = NULL)
        if (k <= 5) {
            pred <- test[c("session_type", "fold", "animal", "session", "trial")]
            pred$pred <- predict(fit, newdata = test, type = "response", re.form = NULL)
            write.csv(pred, file.path(args[1], sprintf("pred_%d_%d.csv", st, k)), row.names = FALSE)
        }
    }
    do.call(rbind, estimates)
}
results <- parallel::mclapply(sort(unique(d$session_type)), fit_type, mc.cores = 3)
stopifnot(all(vapply(results, is.data.frame, logical(1))))
write.csv(do.call(rbind, results), file.path(args[2], "coefficients.csv"), row.names = FALSE)
