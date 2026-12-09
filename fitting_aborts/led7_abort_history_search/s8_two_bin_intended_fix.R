# Fit the same piecewise-exponential GLMM with the scheduled sound time as a predictor.
suppressPackageStartupMessages(library(lme4))
args <- commandArgs(trailingOnly=TRUE)
d <- read.csv(file.path(args[1],"intervals.csv"))
d$animal <- factor(d$animal)
d$recording <- interaction(d$animal,d$session,drop=TRUE)
d$fix_s <- d$intended_fix - .6
base <- event ~ late*(light + previous_correct + previous_abort + previous_light) +
    offset(log(seconds)) + (1|animal) + (1|recording)
forms <- list(shared_fix=update(base,.~.+fix_s), separate_fix=update(base,.~.+late*fix_s))
jobs <- expand.grid(fold=0:5,model=names(forms),stringsAsFactors=FALSE)
run_fit <- function(i) {
    k <- jobs$fold[i]
    m <- jobs$model[i]
    tr <- if (k==0) d else d[d$fold != k & d$previous_scored_fold != k, ]
    fit <- glmer(forms[[m]],data=tr,family=poisson,control=glmerControl(optimizer="nloptwrap"))
    stopifnot(fit@optinfo$conv$opt==0, is.null(fit@optinfo$conv$lme4$messages))
    if (k>0) {
        te <- d[d$fold==k, ]
        te$seconds <- 1
        pred <- predict(fit,newdata=te,type="response",re.form=NULL)
        write.csv(data.frame(id=te$id,rate=pred),file.path(args[1],sprintf("%s_%d.csv",m,k)),row.names=FALSE)
    } else {
        b <- fixef(fit)
        V <- as.matrix(vcov(fit))
        estimates <- list()
        for (term in c("(Intercept)","light","previous_correct","previous_abort","previous_light","fix_s")) {
            change <- if(term=="(Intercept)") "late" else paste0("late:",term)
            L <- matrix(0,2,length(b),dimnames=list(c("early","late"),names(b)))
            L[,term] <- 1
            if (change %in% names(b)) L[2,change] <- 1
            if (change %in% names(b)) L <- rbind(L, late_minus_early=L[2,]-L[1,])
            beta <- drop(L %*% b)
            se <- sqrt(diag(L %*% V %*% t(L)))
            estimates[[term]] <- data.frame(model=m,term=term,period=rownames(L),beta,se,
                lower=beta-qnorm(.975)*se,upper=beta+qnorm(.975)*se,p=2*pnorm(-abs(beta/se)))
        }
        write.csv(do.call(rbind,estimates),file.path(args[2],paste0(m,"_coefficients.csv")),row.names=FALSE)
    }
    message(sprintf("Finished %s fold %d",m,k))
    TRUE
}
ok <- parallel::mclapply(seq_len(nrow(jobs)),run_fit,mc.cores=6,mc.preschedule=FALSE)
stopifnot(all(vapply(ok,identical,logical(1),TRUE)))
