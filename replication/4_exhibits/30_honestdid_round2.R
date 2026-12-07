# l70_honestdid_round4.R: Rambachan and Roth (2023) sensitivity bounds for the
# 2019-start paths of the second round (EL67898R1), computed with HonestDiD.
#
# WHY. Reviewer 1 asks whether the composition result survives plausible
# violations of parallel trends. The revision plan (notes/revision-plan-v3,
# item 6) fixed the exercise before the run: target = the later period against
# the months before the rate rise; restriction = relative magnitudes, post-
# period violations no larger than Mbar times the largest pre-period movement,
# on the log-ratio scale; Mbar from 0 to 2; computed outside MONA from the
# unrestricted quarterly coefficients and their covariance; the breakdown value
# reported whatever it is. It does not repair identification.
#
# THE SERIES (quarterly coefficients, 2019Q1 to 2025Q2, 2022Q1 omitted)
#   pooled 22-25        High x Young, lane 32 (script 86; employers from 2019)
#   women minus men     High x Young x Female, lane 41c (script 110, part F)
#   young women         High x Young + High x Young x Female, lane 41c
#   young men           High x Young, lane 41c
#
# WHY NOT THE QUARTERS THEMSELVES. The quarterly path swings with the season
# (the third quarter of every year sits well below its neighbours: summer jobs), so
# the largest pre-period quarter-to-quarter movement is a seasonal swing, and
# a target averaged over the later window carries a seasonal level that a Q1
# reference does not. Relative magnitudes would then bound the post period by
# the size of summer, not of any trend. So the quarters are first mapped,
# linearly, into seasonally balanced four-quarter periods (each calendar
# quarter weighted equally), and the bounds are computed on those. The map is
# A b with covariance A V A'; no estimate is re-fitted.
#
#   pre1   2019Q1-2019Q4
#   pre2   2020Q1-2020Q4
#   REF    the months before the rate rise, Jan 2021 to Mar 2022, balanced:
#          Q1 = mean(2021Q1, 2022Q1), then 2021Q2, 2021Q3, 2021Q4
#   post1  2022Q2-2023Q1  (rate rise and launch; weight 0)
#   post2  2023Q2-2024Q1  (weight 0)
#   post3  the later window, Jan 2024 to Jun 2025, balanced:
#          Q1 = mean(2024Q1, 2025Q1), Q2 = mean(2024Q2, 2025Q2), 2024Q3, 2024Q4
#          (TARGET, weight 1; shares 2024Q1 with post2, which is harmless: the
#          covariance carries it)
# Every period is rebased on REF, so REF is the normalised zero between the
# last pre-period and the first post-period, as HonestDiD requires.
#
# ADDED, NOT PRE-SPECIFIED: smoothness, SD(M) (Rambachan and Roth's
# restriction for a secular trend; M = 0 extrapolates the pre-period trend
# linearly). With two pre-periods it rests on one second difference. Reported
# beside RM and labelled as added.
#
# INPUT   revision/output/round3_20260923-1234-lane32/{occ_route_prepath,vcov_s78_prepath_22_25}.csv
#         revision/output/round4_20261204-lane41c/{female_path_full,vcov_s110_sex_path_quarter_22_25}.csv
# OUTPUT  revision/output/round4_honestdid/  (gitignored: rests on MONA exports)
#         honestdid_periods.csv, honestdid_rm.csv, honestdid_sd.csv, summary.txt
# RUN     Rscript revision/local/l70_honestdid_round4.R   (about a minute)

suppressPackageStartupMessages(library(HonestDiD))

args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("--file=", "", args[grep("--file=", args)])))
package <- dirname(here)
exports_r2 <- Sys.getenv("CANARIES_EXPORTS_R2", file.path(package, "3_register_mona", "exports_round2"))
L32 <- file.path(package, "3_register_mona", "exports", "2026-09-23_1234_s86")
L41 <- file.path(exports_r2, "round4_20261204-lane41c")
OUT <- file.path(package, "output", "results", "honestdid_round2")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

QS <- as.vector(t(outer(2019:2025, paste0("Q", 1:4), paste0)))
QS <- QS[seq_len(which(QS == "2025Q2"))]                 # 26 quarters
EST <- setdiff(QS, "2022Q1")                              # 25 estimated
stopifnot(length(QS) == 26, length(EST) == 25)

readV <- function(f) as.matrix(read.csv(f, row.names = 1, check.names = FALSE))

# ---- the four quarterly series: coefficient vector and covariance on EST ----
series <- list()
V32 <- readV(file.path(L32, "vcov_s78_prepath_22_25.csv"))
n32 <- paste0("pq_", EST, "_x_high_x_young")
stopifnot(identical(rownames(V32), n32), identical(colnames(V32), n32))
p32 <- read.csv(file.path(L32, "occ_route_prepath.csv"), stringsAsFactors = FALSE)
p32 <- p32[p32$young_band == "22-25" & p32$status == "ok", ]
b32 <- setNames(p32$coef, p32$quarter)[EST]
stopifnot(!anyNA(b32), max(abs(sqrt(diag(V32)) - p32$se[match(EST, p32$quarter)])) < 1e-8)
series[["pooled 22-25"]] <- list(b = unname(b32), V = unname(V32))

V41 <- readV(file.path(L41, "vcov_s110_sex_path_quarter_22_25.csv"))
p41 <- read.csv(file.path(L41, "female_path_full.csv"), stringsAsFactors = FALSE)
p41 <- p41[p41$status == "ok", ]
pick <- function(term) {
  nm <- paste0("pq_", EST, c(hy = "_x_high_x_young", hyf = "_x_high_x_young_x_female")[[term]])
  stopifnot(all(nm %in% rownames(V41)))
  x <- p41[p41$term == term, ]
  b <- setNames(x$coef, x$quarter)[EST]
  stopifnot(!anyNA(b), max(abs(sqrt(diag(V41[nm, nm])) - x$se[match(EST, x$quarter)])) < 1e-8)
  list(b = unname(b), nm = nm)
}
hy <- pick("hy"); hyf <- pick("hyf")
series[["women minus men"]] <- list(b = hyf$b, V = unname(V41[hyf$nm, hyf$nm]))
series[["young men"]]       <- list(b = hy$b,  V = unname(V41[hy$nm, hy$nm]))
S2 <- cbind(diag(25), diag(25))                           # hy + hyf
series[["young women"]] <- list(b = hy$b + hyf$b,
                                V = unname(S2 %*% V41[c(hy$nm, hyf$nm), c(hy$nm, hyf$nm)] %*% t(S2)))

# ---- the linear map: 25 estimated quarters -> 5 periods rebased on REF ----
w <- function(spec) {                     # spec: named weights on quarters
  v <- setNames(numeric(26), QS); v[names(spec)] <- spec; v
}
bal <- function(q1, q2, q3, q4) {         # each calendar quarter 1/4, split within
  x <- c(setNames(rep(1 / (4 * length(q1)), length(q1)), q1),
         setNames(rep(1 / (4 * length(q2)), length(q2)), q2),
         setNames(rep(1 / (4 * length(q3)), length(q3)), q3),
         setNames(rep(1 / (4 * length(q4)), length(q4)), q4))
  tapply(x, names(x), sum)
}
P <- rbind(
  pre1  = w(bal("2019Q1", "2019Q2", "2019Q3", "2019Q4")),
  pre2  = w(bal("2020Q1", "2020Q2", "2020Q3", "2020Q4")),
  post1 = w(bal("2023Q1", "2022Q2", "2022Q3", "2022Q4")),
  post2 = w(bal("2024Q1", "2023Q2", "2023Q3", "2023Q4")),
  post3 = w(bal(c("2024Q1", "2025Q1"), c("2024Q2", "2025Q2"), "2024Q3", "2024Q4")))
REF <- w(bal(c("2021Q1", "2022Q1"), "2021Q2", "2021Q3", "2021Q4"))
stopifnot(all(abs(rowSums(P) - 1) < 1e-12), abs(sum(REF) - 1) < 1e-12)
A <- sweep(P, 2, REF)[, EST]              # 2022Q1 is zero by normalisation: drop it
PERIODS <- rownames(A)
l_vec <- matrix(c(0, 0, 1), ncol = 1)     # target: post3, the later window

MBAR <- seq(0, 2, by = 0.1)
MSD <- c(0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.1)
GRID_LB <- -1; GRID_UB <- 1; GRID_N <- 2001  # step 0.001, contains zero exactly

per <- rm_all <- sd_all <- NULL
L <- c("RAMBACHAN-ROTH BOUNDS, SECOND ROUND (EL67898R1)", strrep("=", 48), "",
       "Target: the later window (Jan 2024-Jun 2025) against the months before the rate",
       "rise (Jan 2021-Mar 2022), both seasonally balanced; two pre-periods (2019, 2020).",
       "Log-ratio scale. 95 per cent. RM = relative magnitudes (pre-specified),",
       "SD = smoothness (added). Breakdown = smallest Mbar whose interval includes zero.", "")
for (s in names(series)) {
  b <- as.vector(A %*% series[[s]]$b)
  V <- A %*% series[[s]]$V %*% t(A)
  se <- sqrt(diag(V))
  per <- rbind(per, data.frame(series = s, period = PERIODS, coef = b, se = se))
  bh <- b; sg <- V
  orig <- constructOriginalCS(betahat = bh, sigma = sg, numPrePeriods = 2,
                              numPostPeriods = 3, l_vec = l_vec, alpha = 0.05)
  rm <- as.data.frame(createSensitivityResults_relativeMagnitudes(
    betahat = bh, sigma = sg, numPrePeriods = 2, numPostPeriods = 3,
    l_vec = l_vec, Mbarvec = MBAR, alpha = 0.05,
    gridPoints = GRID_N, grid.lb = GRID_LB, grid.ub = GRID_UB))
  cov0 <- function(d) d$lb <= 0 & d$ub >= 0
  # refine the breakdown in steps of 0.01
  if (any(cov0(rm)) && !cov0(rm)[1]) {
    i <- which(cov0(rm))[1]
    fine <- setdiff(round(seq(rm$Mbar[i - 1], rm$Mbar[i], by = 0.01), 2), rm$Mbar[c(i - 1, i)])
    rm <- rbind(rm, as.data.frame(createSensitivityResults_relativeMagnitudes(
      betahat = bh, sigma = sg, numPrePeriods = 2, numPostPeriods = 3,
      l_vec = l_vec, Mbarvec = fine, alpha = 0.05,
      gridPoints = GRID_N, grid.lb = GRID_LB, grid.ub = GRID_UB)))
    rm <- rm[order(rm$Mbar), ]
  }
  bd <- if (any(cov0(rm))) min(rm$Mbar[cov0(rm)]) else NA
  sd <- as.data.frame(createSensitivityResults(
    betahat = bh, sigma = sg, numPrePeriods = 2, numPostPeriods = 3,
    l_vec = l_vec, Mvec = MSD, alpha = 0.05))
  rm_all <- rbind(rm_all, cbind(series = s, rm[, c("Mbar", "lb", "ub", "method")],
                                includes_zero = cov0(rm), breakdown_mbar = bd,
                                at_grid_edge = rm$lb <= GRID_LB + 1e-9 | rm$ub >= GRID_UB - 1e-9))
  sd_all <- rbind(sd_all, cbind(series = s, sd[, c("M", "lb", "ub", "method")],
                                includes_zero = cov0(sd)))
  th <- sum(l_vec * b[3:5]); sth <- sqrt(as.numeric(t(l_vec) %*% V[3:5, 3:5] %*% l_vec))
  L <- c(L, sprintf("%s", toupper(s)),
         sprintf("  periods against REF: pre1 %+.4f (%.4f)  pre2 %+.4f (%.4f) | post1 %+.4f (%.4f)  post2 %+.4f (%.4f)  later %+.4f (%.4f)",
                 b[1], se[1], b[2], se[2], b[3], se[3], b[4], se[4], b[5], se[5]),
         sprintf("  largest pre-period movement %.4f (2019->2020 %+.4f, 2020->REF %+.4f)",
                 max(abs(c(b[2] - b[1], -b[2]))), b[2] - b[1], -b[2]),
         sprintf("  target %+.4f (%.4f); conventional CI [%+.4f, %+.4f]", th, sth, orig$lb, orig$ub))
  for (m in c(0, 0.5, 1, 1.5, 2)) {
    r <- rm[abs(rm$Mbar - m) < 1e-9, ]
    L <- c(L, sprintf("  RM Mbar %.1f: [%+.4f, %+.4f]%s", m, r$lb, r$ub,
                      if (cov0(r)) "  includes 0" else ""))
  }
  L <- c(L, sprintf("  RM breakdown Mbar: %s", if (is.na(bd)) "none up to 2 (zero excluded throughout)" else sprintf("%.2f", bd)))
  for (m in c(0, 0.01, 0.02, 0.05)) {
    r <- sd[abs(sd$M - m) < 1e-9, ]
    L <- c(L, sprintf("  SD M %.3f: [%+.4f, %+.4f]%s", m, r$lb, r$ub,
                      if (cov0(r)) "  includes 0" else ""))
  }
  L <- c(L, "")
}
L <- c(L, "The pooled series is lane 32's panel (employers from 2019), not Table 1's January 2021",
       "panel; the three sex series are lane 41c's. Seasonally balanced targets differ by",
       "construction from Table 1's period-model contrasts.")
write.csv(per, file.path(OUT, "honestdid_periods.csv"), row.names = FALSE)
write.csv(rm_all, file.path(OUT, "honestdid_rm.csv"), row.names = FALSE)
write.csv(sd_all, file.path(OUT, "honestdid_sd.csv"), row.names = FALSE)
writeLines(L, file.path(OUT, "summary.txt"))
cat(L, sep = "\n")
