# Fit early/late models with pammtools on the supplied risk intervals.
suppressPackageStartupMessages(library(mgcv))
suppressPackageStartupMessages(library(pammtools))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(args[1])
out <- args[2]
dir.create(out, showWarnings = FALSE, recursive = TRUE)
d$animal <- factor(d$animal)
d$recording <- interaction(d$animal, d$session, drop = TRUE)
d$fix_s <- d$intended_fix - 0.6
d$offset <- log(d$seconds)
base <- event ~ late * (light + previous_correct + previous_abort + previous_light) +
    s(animal, bs = "re") + s(recording, bs = "re")
forms <- list(separate_history = base, shared_fix = update(base, . ~ . + fix_s),
              separate_fix = update(base, . ~ . + late * fix_s))

if ("split_led_onset" %in% args[-(1:2)]) {
    split <- update(forms$separate_fix, . ~ . - light - late:light +
                    early_onset_light + late_onset_light + late:early_onset_light + late:late_onset_light)
    forms <- list(separate_fix = forms$separate_fix, split_onset_fix = split)
    if ("shared_led_weights" %in% args[-(1:2)])
        forms <- list(shared_onset_fix = update(split, . ~ . - late:early_onset_light - late:late_onset_light))
    if ("all_shared_weights" %in% args[-(1:2)])
        forms <- list(all_shared_fix = event ~ late + early_onset_light + late_onset_light +
                      previous_correct + previous_abort + previous_light + fix_s +
                      s(animal, bs = "re") + s(recording, bs = "re"))
    if ("two_intercepts_no_fix" %in% args[-(1:2)])
        forms <- list(two_intercepts_no_fix = update(forms$all_shared_fix, . ~ . - fix_s))
    if ("led_history_interactions" %in% args[-(1:2)])
        forms <- list(led_history_interactions = update(forms$two_intercepts_no_fix, . ~ . +
                      (early_onset_light + late_onset_light):(previous_correct + previous_abort + previous_light)))
    if ("interaction_fix_intercepts" %in% args[-(1:2)]) {
        two <- event ~ late + fix_s + (early_onset_light + late_onset_light) *
            (previous_correct + previous_abort + previous_light) +
            s(animal, bs = "re") + s(recording, bs = "re")
        if (any(c("led_gap", "completed_gap") %in% args[-(1:2)])) two <- update(two, . ~ . + gap_s)
        forms <- list(one_fix_interactions = update(two, . ~ . - late), two_fix_interactions = two)
    }
    if ("single_intercept" %in% args[-(1:2)])
        forms <- list(single_intercept = update(forms$all_shared_fix, . ~ . - late))
}

fit_fold <- function(k) {
    tr <- if (k == 0) d else d[d$fold != k & d$previous_scored_fold != k, ]
    te <- d[d$fold == k, ]
    if ("led_gap" %in% args[-(1:2)]) {
        off <- tr$led == 0 & !duplicated(tr[c("animal", "session", "trial")]) & is.finite(tr$timed_fix)
        m <- median(tr$timed_fix[off])
        stopifnot(is.finite(m))
        tr$gap_s <- with(tr, ifelse(previous_light == 1, gap_entry_s + ifelse(led == 1, LED_onset_wrt_fix, m), 0))
        if (k > 0) te$gap_s <- with(te, ifelse(previous_light == 1, gap_entry_s + ifelse(led == 1, LED_onset_wrt_fix, m), 0))
        stopifnot(all(is.finite(tr$gap_s)), all(is.finite(te$gap_s)))
        write.csv(data.frame(fold = k, off_trials = sum(off), median_off_fix_s = m),
                  file.path(out, paste0("gap_median_", k, ".csv")), row.names = FALSE)
    }
    predictions <- data.frame(id = te$id)
    for (model in names(forms)) {
        fit <- pamm(forms[[model]], data = tr, engine = "bam", method = "ML",
                    use.chol = TRUE, chunk.size = 8000)
        stopifnot(fit$converged, all(is.finite(coef(fit))))
        if (k > 0) {
            # predict.bam omits an offset supplied as a fitting argument.
            # A zero log offset corresponds to a rate for one second.
            te$offset <- 0
            te$seconds <- 1
            predictions[[model]] <- predict(fit, newdata = te, type = "response")
        } else {
            b <- coef(fit)
            terms <- c("(Intercept)", "light", "previous_correct", "previous_abort", "previous_light")
            if ("early_onset_light" %in% names(b))
                terms <- c(setdiff(terms, "light"), "early_onset_light", "late_onset_light")
            if (model %in% c("led_history_interactions", "one_fix_interactions", "two_fix_interactions")) {
                interactions <- grep(":", names(b), value = TRUE)
                stopifnot(length(interactions) == 6L)
                terms <- c(terms, interactions)
            }
            if ("fix_s" %in% names(b)) terms <- c(terms, "fix_s")
            if ("gap_s" %in% names(b)) terms <- c(terms, "gap_s")
            changes <- ifelse(terms == "(Intercept)", "late", paste0("late:", terms))
            # Add the phase interaction to recover the late coefficient and its covariance.
            L <- diag(length(b))[match(terms, names(b)), , drop = FALSE]
            late_L <- L
            has_change <- which(changes %in% names(b))
            late_L[cbind(has_change, match(changes[has_change], names(b)))] <- 1
            L <- rbind(L, late_L)
            beta <- drop(L %*% b)
            se <- sqrt(rowSums((L %*% vcov(fit)) * L))
            estimates <- data.frame(term = rep(terms, 2), period = rep(c("early", "late"), each = length(terms)),
                                    beta, se, lower = beta - qnorm(.975) * se, upper = beta + qnorm(.975) * se)
            write.csv(estimates, file.path(out, paste0(model, "_betas.csv")), row.names = FALSE)
        }
        message("Finished fold ", k, " ", model)
    }
    if (k > 0) write.csv(predictions, file.path(out, paste0("fold_", k, ".csv")), row.names = FALSE)
    TRUE
}
done <- parallel::mclapply(0:5, fit_fold, mc.cores = 6)
stopifnot(all(vapply(done, identical, logical(1), TRUE)))
