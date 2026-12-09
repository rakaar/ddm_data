# Independent fit to explicitly constructed Poisson risk intervals, outside pammtools.
suppressPackageStartupMessages(library(mgcv))
args <- commandArgs(trailingOnly=TRUE)
d <- read.csv(args[1])
out <- args[2]
d$animal <- factor(d$animal)
d$rec <- interaction(d$animal, d$session, drop=TRUE)
base <- event ~ late + fix + (early_led + later_led)*(correct + abort_prev + exposed) +
    s(animal,bs="re") + s(rec,bs="re") + offset(log(dt))
forms <- list(no_gap=base, linear=update(base,.~.+gap), curved=update(base,.~.+gap+h1+h2),
              phase=update(base,.~.+gap+gap:late), entry=update(base,.~.+entry),
              components=update(base,.~.+entry+endpoint),
              entry_curved=update(base,.~.+entry+e1+e2))
only_entry <- "entry_curve_only" %in% args
if (only_entry) forms <- forms["entry_curved"]
if ("history_audit" %in% args) {
    reduced <- event ~ late + fix + (early_led + later_led)*exposed + gap +
        s(animal,bs="re") + s(rec,bs="re") + offset(log(dt))
    f <- bam(reduced,data=d,family=poisson("log"),method="ML",use.chol=TRUE,chunk.size=8000)
    stopifnot(isTRUE(f$converged))
    beta <- unname(coef(f)["gap"])
    se <- sqrt(unname(vcov(f)["gap","gap"]))
    write.csv(data.frame(beta,se,lo=beta-1.96*se,hi=beta+1.96*se),
              file.path(out,"without_previous_outcome.csv"),row.names=FALSE)
    quit(save="no")
}
run_fold <- function(k) {
    tr <- if (k==0) d else d[d$fold!=k & d$previous_scored_fold!=k,]
    te <- d[d$fold==k,]
    u <- !duplicated(tr[c("animal","session","trial")]) & tr$exposed==1
    q <- unname(quantile(tr$gap[u], c(1/3,2/3,.99)))
    eq <- unname(quantile(tr$entry[u], c(1/3,2/3,.99)))
    tr$h1 <- pmax(tr$gap-q[1],0)
    tr$h2 <- pmax(tr$gap-q[2],0)
    tr$e1 <- pmax(tr$entry-eq[1],0)
    tr$e2 <- pmax(tr$entry-eq[2],0)
    if (k>0) {
        te$h1 <- pmax(te$gap-q[1],0)
        te$h2 <- pmax(te$gap-q[2],0)
        te$e1 <- pmax(te$entry-eq[1],0)
        te$e2 <- pmax(te$entry-eq[2],0)
        te$dt <- 1 # Explicitly predict the event rate for one second.
    }
    fs <- forms
    if (k==0 && !only_entry) {
        fs$one_intercept <- update(fs$linear,.~.-late)
        tr$gap10 <- tr$gap/10
        fs$ten_seconds <- update(fs$linear, .~.-gap+gap10)
        tr$capped_gap <- pmin(tr$gap, q[3])
        fs$capped <- update(base,.~.+capped_gap)
    }
    preds <- data.frame(id=te$id)
    co <- list()
    for (m in names(fs)) {
        fit <- bam(fs[[m]], data=tr, family=poisson("log"), method="ML", use.chol=TRUE, chunk.size=8000)
        stopifnot(isTRUE(fit$converged), all(is.finite(coef(fit))))
        b <- coef(fit); V <- vcov(fit)
        L <- diag(length(b)); rownames(L) <- colnames(L) <- names(b)
        terms <- intersect(c("gap","entry","endpoint","gap10","capped_gap"), names(b))
        L <- L[terms,,drop=FALSE]
        if (m %in% c("curved","entry_curved")) {
            L <- L[rep(1,3),,drop=FALSE]
            hinges <- if (m=="curved") c("h1","h2") else c("e1","e2")
            L[2:3,hinges[1]] <- 1; L[3,hinges[2]] <- 1
            rownames(L) <- c("short_slope","middle_slope","long_slope")
        }
        if (m=="phase") {
            L <- L[c(1,1),,drop=FALSE]
            L[2,intersect(names(b),c("gap:late","late:gap"))] <- 1
            rownames(L) <- c("early_slope","late_slope")
        }
        if (nrow(L)) {
            beta <- as.vector(L %*% b)
            se <- sqrt(rowSums((L %*% V)*L))
            knots <- if (m=="entry_curved") eq else q
            co[[m]] <- data.frame(fold=k,model=m,term=rownames(L),beta,se,lo=beta-1.96*se,hi=beta+1.96*se,
                                  knot1=knots[1],knot2=knots[2],cap99=knots[3])
        }
        if (k) preds[[m]] <- predict(fit,te,type="response")
        message(k," ",m)
    }
    write.csv(do.call(rbind,co),file.path(out,paste0("coef_",k,".csv")),row.names=FALSE)
    if(k) write.csv(preds,file.path(out,paste0("pred_",k,".csv")),row.names=FALSE)
    TRUE
}
done <- parallel::mclapply(0:5,run_fold,mc.cores=6)
stopifnot(all(vapply(done,identical,logical(1),TRUE)))
