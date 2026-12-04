# Weighted and subsampled binomial GLMMs. Called by fit_pooled_trial_led_gap_glmm.py.
suppressPackageStartupMessages(library(lme4))
work <- commandArgs(trailingOnly = TRUE)[1]
data <- read.csv(file.path(work, "trial_design.csv"))
data$animal <- factor(data$animal)
data$recording <- factor(paste(data$animal, data$session, sep = "/"))
data$gap <- ifelse(data$previous_LED_experienced == 1, data$LED_free_gap_s, 0)
stopifnot(all(is.finite(data$gap)))
jobs <- expand.grid(fold = 1:5, session_type = 7:9)

fit_fold <- function(job) {
    st <- jobs$session_type[job]
    k <- jobs$fold[job]
    rows <- droplevels(data[data$session_type == st, ])
    test <- rows[rows$fold == k, ]
    train <- rows[rows$fold != k & rows$previous_scored_fold != k, ]
    probs <- data.frame(row = test$row)
    fits <- list()
    intercepts <- list()

    for (method in c("subsample", "weighted")) {
        tr <- train
        if (method == "subsample") {
            tr <- tr[tr[[paste0("subsample_fold_", k)]] == 1, ]
            tr$w <- 1
        } else {
            n <- table(tr$abort)
            tr$w <- nrow(tr) / (2 * as.numeric(n[as.character(tr$abort)]))
        }
        stopifnot(isTRUE(all.equal(sum(tr$w[tr$abort == 0]), sum(tr$w[tr$abort == 1]))),
                  all(test$recording %in% tr$recording))
        # Training-only reparameterization. Retrieve coefficients on original seconds below.
        center <- vapply(tr[c("intended_fix", "gap")], weighted.mean, numeric(1), w = tr$w)
        scale <- sqrt(vapply(names(center), function(name)
            weighted.mean((tr[[name]] - center[name])^2, tr$w), numeric(1)))
        for (name in names(center)) {
            tr[[paste0(name, "_z")]] <- (tr[[name]] - center[name]) / scale[name]
            test[[paste0(name, "_z")]] <- (test[[name]] - center[name]) / scale[name]
        }
        baseline <- abort ~ previous_reward + previous_LED_experienced + previous_abort +
            intended_fix_z + (1 | animal) + (1 | recording)
        history <- update(baseline, . ~ . - intended_fix_z)
        formulas <- list(baseline = baseline, with_gap = update(baseline, . ~ . + gap_z),
                         no_gap_no_intended_fix = history, with_gap_no_intended_fix = update(history, . ~ . + gap_z))
        for (model in names(formulas)) {
            formula <- formulas[[model]]
            for (optimizer in c("bobyqa", "nloptwrap")) {
                control <- glmerControl(optimizer = optimizer)
                fit <- withCallingHandlers(
                    glmer(formula, data = tr, family = binomial(), weights = w, nAGQ = 1, control = control),
                    warning = function(warn) {
                        # Fractional class weights deliberately define the weighted log loss.
                        if (grepl("non-integer #successes", conditionMessage(warn), fixed = TRUE))
                            invokeRestart("muffleWarning")
                    }
                )
                messages <- fit@optinfo$conv$lme4$messages
                problems <- messages[!grepl("boundary (singular)", messages, fixed = TRUE)]
                if (fit@optinfo$conv$opt == 0 && !length(problems)) break
            }
            if (fit@optinfo$conv$opt != 0 || length(problems))
                stop(paste(st, k, method, model, paste(problems, collapse = ", ")))
            id <- paste(method, model, sep = "_")
            probs[[id]] <- predict(fit, newdata = test, re.form = NULL, type = "response")
            b <- fixef(fit)
            b_fix <- if ("intended_fix_z" %in% names(b)) unname(b["intended_fix_z"] / scale["intended_fix"]) else 0
            b_gap <- if ("gap_z" %in% names(b)) unname(b["gap_z"] / scale["gap"]) else 0
            b0 <- unname(b["(Intercept)"] - b_fix * center["intended_fix"] - b_gap * center["gap"])
            sd <- as.data.frame(VarCorr(fit))
            log_info <- data.frame(session_type = st, fold = k, method = method, model = model)
            fits[[id]] <- cbind(log_info, data.frame(
                train_rows = nrow(tr), test_rows = nrow(test), train_aborts = sum(tr$abort),
                abort_weight = tr$w[match(1, tr$abort)], valid_weight = tr$w[match(0, tr$abort)],
                intercept = b0, previous_reward = unname(b["previous_reward"]),
                previous_LED_experienced = unname(b["previous_LED_experienced"]),
                previous_abort = unname(b["previous_abort"]), intended_fix = b_fix, gap = b_gap,
                animal_sd = sd$sdcor[sd$grp == "animal"], session_sd = sd$sdcor[sd$grp == "recording"],
                optimizer = optimizer, optimizer_code = fit@optinfo$conv$opt, singular = isSingular(fit),
                lme4 = as.character(packageVersion("lme4"))))
            effects <- ranef(fit, condVar = FALSE)
            rat_shift <- effects$animal[test$animal |> as.character(), 1]
            session_shift <- effects$recording[test$recording |> as.character(), 1]
            check <- b0 + b_fix*test$intended_fix + b_gap*test$gap + rat_shift + session_shift +
                b["previous_reward"]*test$previous_reward + b["previous_abort"]*test$previous_abort +
                b["previous_LED_experienced"]*test$previous_LED_experienced
            stopifnot(max(abs(plogis(check) - probs[[id]])) < 1e-10)
            intercepts[[id]] <- do.call(rbind, lapply(names(effects), function(group) {
                shifts <- effects[[group]]
                data.frame(session_type = st, fold = k, method = method, model = model, group = group,
                           level = rownames(shifts), intercept_shift = shifts[, 1])
            }))
        }
    }
    suffix <- sprintf("%d_%d.csv", st, k)
    for (kind in c("pred", "est", "offset")) {
        table <- switch(kind, pred = probs, est = do.call(rbind, fits), offset = do.call(rbind, intercepts))
        write.csv(table, file.path(work, paste0(kind, "_", suffix)), row.names = FALSE)
    }
    message(sprintf("Finished session type %d, fold %d (%d fits)", st, k, length(fits)))
    TRUE
}

workers <- min(nrow(jobs), as.integer(Sys.getenv("GLMM_WORKERS", "5")))
ok <- parallel::mclapply(seq_len(nrow(jobs)), fit_fold, mc.cores = workers, mc.preschedule = FALSE)
stopifnot(all(vapply(ok, identical, logical(1), TRUE)))
