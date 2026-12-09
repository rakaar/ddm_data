suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly = TRUE)
d <- read.csv(file.path(args[1], "intervals.csv"))
d$animal <- factor(d$animal)
d$recording <- interaction(d$animal,d$session,drop=TRUE)
history <- c("previous_correct","previous_abort","previous_light")
forms <- list(no_history = event ~ late*light + offset(log(seconds)) + (1|animal) + (1|recording),
              shared_history = event ~ late*light + previous_correct + previous_abort + previous_light +
                  offset(log(seconds)) + (1|animal) + (1|recording),
              separate_history = event ~ late*(light + previous_correct + previous_abort + previous_light) +
                  offset(log(seconds)) + (1|animal) + (1|recording))
run_fold <- function(k) {
    tr <- if (k==0) d else d[d$fold != k & d$previous_scored_fold != k, ]
    # Identical design and random effects within each cell: summing counts and durations
    # preserves the event-time likelihood up to a parameter-independent constant.
    z <- aggregate(tr[c("event","seconds")], tr[c("recording","animal","late","light",history)], sum)
    if (k>0) {
        te <- d[d$fold==k, ]
        te$seconds <- 1  # predict a rate per second, independent of observed interval length
        pred <- data.frame(id=te$id)
    }
    estimates <- list()
    for (m in names(forms)) {
        fit <- glmer(forms[[m]],data=z,family=poisson,control=glmerControl(optimizer="bobyqa",optCtrl=list(maxfun=150000)))
        stopifnot(fit@optinfo$conv$opt==0, is.null(fit@optinfo$conv$lme4$messages))
        if (k>0) {
            pred[[m]] <- as.numeric(predict(fit,te,type="response"))
        } else if (m=="separate_history") {
            b <- fixef(fit)
            V <- as.matrix(vcov(fit))
            for (term in c("(Intercept)","light",history)) {
                change <- if (term=="(Intercept)") "late" else paste0("late:",term)
                L <- matrix(0,3,length(b),dimnames=list(c("early","late","late_minus_early"),names(b)))
                L[c(1,2),term] <- 1
                L[c(2,3),change] <- 1
                beta <- drop(L %*% b)
                se <- sqrt(diag(L %*% V %*% t(L)))
                estimates[[term]] <- data.frame(term=term,period=rownames(L),beta,se,
                    lower=beta-qnorm(.975)*se,upper=beta+qnorm(.975)*se,p=2*pnorm(-abs(beta/se)))
            }
            write.csv(do.call(rbind,estimates),file.path(args[2],"coefficients.csv"),row.names=FALSE)
        }
    }
    if (k>0) write.csv(pred,file.path(args[1],paste0("pred_",k,".csv")),row.names=FALSE)
    TRUE
}
ok <- parallel::mclapply(0:5,run_fold,mc.cores=6)
stopifnot(all(vapply(ok,identical,logical(1),TRUE)))
