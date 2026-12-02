# Cross-check of the SYNC longitudinal analysis in R (SIMULATED data).
#
# analyze_longitudinal.py fits its models with code written for this project.
# This script refits the same models with the standard R packages used in the
# Stanford Change Lab tutorials (lme4, nlme, glmmTMB), so the two can be compared.
#
# Usage: Rscript crosscheck_longitudinal.R IN_DIR OUT_JSON

suppressPackageStartupMessages({library(lme4); library(nlme); library(glmmTMB); library(jsonlite)})
args <- commandArgs(trailingOnly = TRUE)
IN <- args[1]; OUT <- args[2]

trials <- read.csv(file.path(IN, "sync_longitudinal_trials.csv"), comment.char = "#")
people <- read.csv(file.path(IN, "sync_longitudinal_people.csv"), comment.char = "#")
d <- merge(trials, people, by = "participant")
d <- d[order(d$participant, d$session, d$block, d$trial), ]
d$completed <- d$completed == "True"; d$hit <- as.integer(d$hit == "True")
d$hard <- as.integer(d$difficulty == "hard"); d$lns <- log(d$session)
d$age_c <- d$age - 9; d$grp <- as.integer(d$group == "B")
d$log_mt <- log(d$mt_ms); d$log_rt <- log(d$rt_ms)
d$ps <- interaction(d$participant, d$session, drop = TRUE)
d$bid <- interaction(d$participant, d$session, d$difficulty, drop = TRUE)
done <- d[d$completed, ]
res <- list(R = R.version.string, lme4 = as.character(packageVersion("lme4")), nlme = as.character(packageVersion("nlme")),
            glmmTMB = as.character(packageVersion("glmmTMB")))
ci <- function(est, se) list(est = unname(est), lo = unname(est - 1.96 * se), hi = unname(est + 1.96 * se))

# B. where the variation sits (lme4)
shares <- function(col) {
  m <- lmer(as.formula(paste(col, "~ hard + (1 | participant) + (1 | ps)")), done[!is.na(done[[col]]), ], REML = FALSE)
  v <- as.data.frame(VarCorr(m)); tot <- sum(v$vcov)
  list(child = v$vcov[v$grp == "participant"] / tot, session = v$vcov[v$grp == "ps"] / tot, trial = v$vcov[v$grp == "Residual"] / tot)
}
res$B <- list(`Movement time` = shares("log_mt"), `Reaction time` = shares("log_rt"), `Endpoint error` = shares("endpoint_error"))

# C. growth curve on block averages (lme4)
blk <- aggregate(cbind(log_mt, lns, hard, age_c, grp) ~ participant + session + difficulty, done, mean)
gm <- lmer(log_mt ~ lns + hard + age_c + grp + (lns | participant), blk, REML = TRUE)
cf <- summary(gm)$coefficients
res$C <- list(fixed = lapply(c(lns = "lns", hard = "hard", age_c = "age_c", grp = "grp"), function(k) ci(cf[k, 1], cf[k, 2])),
              slope_sd = attr(VarCorr(gm)$participant, "stddev")[["lns"]])

# D. hits as a yes/no outcome (lme4, adaptive quadrature)
gh <- glmer(hit ~ hard + lns + age_c + grp + (1 | participant), d, family = binomial, nAGQ = 15)
cf <- summary(gh)$coefficients
res$D <- list(odds = lapply(c(hard = "hard", lns = "lns", age_c = "age_c", grp = "grp"),
                            function(k) lapply(ci(cf[k, 1], cf[k, 2]), exp)),
              child_sd = attr(VarCorr(gh)$participant, "stddev")[[1]])

# E. predictors of the wobble, without child-specific wobble (glmmTMB: dispersion model on the log variance)
ls1 <- glmmTMB(log_mt ~ hard + lns + age_c + grp + (1 | participant) + (1 | ps), dispformula = ~ age_c + grp + hard, data = done)
cf <- summary(ls1)$coefficients$disp
res$E_glmmTMB <- lapply(c(age_c = "age_c", grp = "grp", hard = "hard"), function(k) ci(cf[k, 1], cf[k, 2]))
# the same model as written in the Change Lab tutorial (nlme: varExp for age, varIdent for group and level).
# varExp models the SD as exp(delta * x), so the effect on the log variance is 2 * delta.
done$grpf <- factor(done$grp); done$hardf <- factor(done$hard)
ls2 <- lme(log_mt ~ hard + lns + age_c + grp, random = ~ 1 | participant / session, data = done, method = "ML",
           weights = varComb(varExp(form = ~ age_c), varIdent(form = ~ 1 | grpf), varIdent(form = ~ 1 | hardf)),
           control = lmeControl(opt = "optim", maxIter = 200, msMaxIter = 200))
vs <- coef(ls2$modelStruct$varStruct, unconstrained = FALSE)
res$E_nlme <- list(age_c = unname(2 * vs[1]), grp = unname(2 * log(vs[2])), hard = unname(2 * log(vs[3])))

# G. slower reaction after a miss, with the miss split into this trial / this block / this child (lme4)
d$prev_miss <- ave(d$hit, d$bid, FUN = function(h) c(NA, 1 - head(h, -1)))
t2 <- d[d$completed & !is.na(d$prev_miss), ]
t2$miss_trait <- ave(t2$prev_miss, t2$participant); t2$miss_block <- ave(t2$prev_miss, t2$bid)
t2$miss_state <- t2$prev_miss - t2$miss_block; t2$miss_day <- t2$miss_block - t2$miss_trait
t2$early <- exp(-(t2$trial - 1) / 4)
pm <- lmer(log_rt ~ miss_state + miss_trait + hard + lns + miss_day + early + (1 | participant) + (1 | ps), t2, REML = FALSE)
cf <- summary(pm)$coefficients
res$G_post_miss <- ci(cf["miss_state", 1], cf["miss_state", 2])

# G. session-to-session carry-over (nlme: each child's own curve, plus a state that fades with the gap
# between sessions, plus noise). Here the noise is estimated; the Python model takes it from the trials.
done$adj <- done$log_mt - fixef(gm)[["hard"]] * done$hard
ses <- aggregate(cbind(adj, lns, age_c, grp) ~ participant + session, done, mean)
ses <- ses[order(ses$participant, ses$session), ]
sm <- tryCatch(lme(adj ~ lns + age_c + grp, random = ~ lns | participant, data = ses, method = "ML",
                   correlation = corExp(form = ~ session | participant, nugget = TRUE),
                   control = lmeControl(opt = "optim", maxIter = 200, msMaxIter = 200)), error = function(e) NULL)
if (!is.null(sm)) {
  cs <- coef(sm$modelStruct$corStruct, unconstrained = FALSE)
  res$G_session <- list(phi = unname(exp(-1 / cs[["range"]])), nugget = unname(cs[["nugget"]]))
}

# H. re-entries: zero-inflated Poisson with a random intercept per child (glmmTMB)
zp <- glmmTMB(reentries ~ hard + lns + age_c + grp + (1 | participant), ziformula = ~ 1, family = poisson, data = done)
cf <- summary(zp)$coefficients
res$H <- list(coefs = lapply(c(hard = "hard", lns = "lns", age_c = "age_c", grp = "grp"), function(k) ci(cf$cond[k, 1], cf$cond[k, 2])),
              clean = lapply(ci(cf$zi[1, 1], cf$zi[1, 2]), plogis))
pp <- glmmTMB(reentries ~ hard + lns + age_c + grp + (1 | participant), family = poisson, data = done)
res$H$aic <- list(poisson = AIC(pp), zip = AIC(zp))

write_json(res, OUT, auto_unbox = TRUE, digits = 8, pretty = TRUE)
cat("wrote", OUT, "\n")
