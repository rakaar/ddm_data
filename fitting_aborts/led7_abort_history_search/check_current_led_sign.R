# Run from the repository root. Recreate the balanced full-data refits in the figure.
suppressPackageStartupMessages(library(lme4))
root <- "fitting_aborts/led7_abort_history_search/results"
combined <- file.path(root, "subsampled_current_exposure_with_gap_outcome_factor")
out <- file.path(root, "current_led_sign_check")
dir.create(out, showWarnings = FALSE)
d <- read.csv(gzfile(file.path(root, "pooled_trial_led_gap_glmm/heldout_trials.csv.gz")))
exposure <- read.csv(gzfile(file.path(combined, "predictions.csv.gz")))
stopifnot(identical(d[c("session_type","animal","session","trial","led","abort")],
                    exposure[c("session_type","animal","session","trial","led","abort")]))
d$current_LED_experienced <- exposure$current_LED_experienced
counts <- aggregate(cbind(aborts = d$abort, trials = rep(1L,nrow(d))),
                    by = d[c("session_type","animal","led","current_LED_experienced")], FUN = sum)
write.csv(counts, file.path(out, "counts.csv"), row.names = FALSE)
d$animal <- factor(d$animal)
d$recording <- interaction(d$animal,d$session,drop = TRUE)
d$previous_outcome <- factor(ifelse(d$previous_reward == 1, "correct",
                             ifelse(d$previous_abort == 1,"abort","incorrect")),
                             levels = c("incorrect","correct","abort"))
d$gap <- ifelse(d$previous_LED_experienced == 1, d$LED_free_gap_s, 0)
reference <- read.csv(file.path(combined, "coefficients.csv"))
reference <- subset(reference, fit == "full" & term == "current_LED_experienced")
check_type <- function(st) {
    rows <- droplevels(d[d$session_type == st, ])
    set.seed(20261204 + st)
    aborts <- which(rows$abort == 1)
    valids <- sample(which(rows$abort == 0), length(aborts), replace = FALSE)
    train <- rows[sort(c(aborts,valids)), ]
    fits <- list(
        raw_exposure = abort ~ current_LED_experienced,
        session_exposure = abort ~ current_LED_experienced + (1|animal) + (1|recording),
        fixation_session_exposure = abort ~ intended_fix + current_LED_experienced + (1|animal) + (1|recording),
        full_exposure = abort ~ previous_outcome + previous_LED_experienced + intended_fix +
            current_LED_experienced + gap + (1|animal) + (1|recording),
        full_assignment = abort ~ previous_outcome + previous_LED_experienced + intended_fix +
            led + gap + (1|animal) + (1|recording))
    result <- list()
    for (name in names(fits)) {
        if (name == "raw_exposure") {
            fit <- glm(fits[[name]], data = train, family = binomial())
        } else {
            fit <- glmer(fits[[name]], data = train, family = binomial(),
                         control = glmerControl(optimizer = "bobyqa"))
            stopifnot(fit@optinfo$conv$opt == 0, is.null(fit@optinfo$conv$lme4$messages))
        }
        term <- if (name == "full_assignment") "led" else "current_LED_experienced"
        co <- coef(summary(fit))[term, ]
        result[[name]] <- data.frame(session_type = st, model = name, beta = unname(co[1]),
                                     se = unname(co[2]), p = unname(co[4]))
    }
    stopifnot(abs(result$full_exposure$beta - reference$beta[reference$session_type == st]) < 0.0001)
    do.call(rbind, result)
}
res <- parallel::mclapply(7:9, check_type, mc.cores = 3)
stopifnot(all(vapply(res, is.data.frame, logical(1))))
res <- do.call(rbind,res)
write.csv(res, file.path(out, "led_coefficients.csv"), row.names = FALSE)
print(res)
