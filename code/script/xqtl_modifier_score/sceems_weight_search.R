#!/usr/bin/env Rscript
# sceems_weight_search.R
#
# Feature-category weight search of scEEMS 2.0 (R port of 5_model_training/search_feature_weights.py and
# select_feature_weights.py; shared code in sceems_common.R), with GPareto in place of optuna.
#
# CatBoost feature weights multiply the score of every candidate split on a feature. The search tunes one weight per
# feature category (CATS: CRE, Enformer, chromBPNet, ABC, TF, abs_gpn, gene_lof, variant_type), each in [1, 100] on a
# log scale, for one cohort on one chromosome parity, with two objectives:
#   maximize AUPRC under leave-one-chromosome-out cross-validation within the parity: for each chromosome of the
#            parity that has a test set, train on the other chromosomes of the parity and score its test set; the
#            AUPRC is that of the pooled held-out predictions;
#   minimize complexity = sum over categories c of (1 + log10 n_c) |log10 w_c|, n_c the number of features in c.
# Trials: 3 seed configurations (all weights 1; Enformer, chromBPNet, TF and GPN-STAR x10; the same with GPN-STAR
# x50), --n-sobol Owen-scrambled Sobol points (spacefillr), then --n-gp points that maximize the expected hypervolume
# improvement of the two objectives (GPareto crit_EHI): AUPRC is modelled by a DiceKriging Matern 5/2 GP whose noise
# variance is estimated (predictions are of the noise-free AUPRC), complexity is exact; the reference point is, per
# objective, the worst observed value plus 10% of (worst - mean); 2,048 Sobol candidates, then L-BFGS-B from the 5
# best. The parameters are u_c = log10(w_c) / 2 in [0, 1]. Every trial is appended to the trial table, so a rerun
# resumes where the last one stopped.
#
# Steps (--step):
#   search  one parity: the trial table --trials (TSV)
#   select  best_configs_<cohort>.json (--out) from the odd and even trial tables, in the format of the data release's
#           model_training/feature_weights/: per parity, "best" (the weights sceems_train.R uses) = the highest-AUPRC
#           trial of the GP phase (all trials if the search has not reached it), and "band_knee" (reference only) =
#           the lowest-complexity Pareto-optimal trial of that pool within 0.005 AUPRC of "best"
# The weights selected on one parity are applied to models held out on the other (sceems_train.R), so the search
# never sees the chromosome a model is evaluated on.

.d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
source(file.path(.d, "sceems_common.R"))
suppressPackageStartupMessages(library(argparser))

p <- arg_parser("scEEMS feature-category weight search (see --step)")
p <- add_argument(p, "--step", type = "character", help = "search or select")
p <- add_argument(p, "--cohort", type = "character", help = "cohort, e.g. Mic_mega_eQTL (data file names use it)")
p <- add_argument(p, "--parity", type = "character", help = "[search] odd or even")
p <- add_argument(p, "--train-dir", type = "character", help = "[search] directory of the training tables")
p <- add_argument(p, "--test-dir", type = "character", help = "[search] directory of the test tables")
p <- add_argument(p, "--gene-lof", type = "character", help = "[search] GeneBayes gene constraint xlsx")
p <- add_argument(p, "--gnomad-maf", type = "character",
                  help = "[search] gnomAD frequencies: directory of gnomad_MAF_<chrom>.tsv or one TSV")
p <- add_argument(p, "--gpn-star", type = "character", help = "[search] GPN-STAR scores parquet")
p <- add_argument(p, "--columns-dict", type = "character", help = "[search] columns_dict.json (sceems_release.py)")
p <- add_argument(p, "--trials", type = "character", help = "[search] trial table (TSV), created or resumed")
p <- add_argument(p, "--n-sobol", type = "numeric", default = 40, help = "[search] Sobol trials")
p <- add_argument(p, "--n-gp", type = "numeric", default = 40, help = "[search] Gaussian-process trials")
p <- add_argument(p, "--seed", type = "numeric", default = SEED, help = "[search] seed of the Sobol points and GP steps")
p <- add_argument(p, "--threads", type = "numeric", default = 0, help = "[search] CatBoost threads (0: all cores)")
p <- add_argument(p, "--odd-trials", type = "character", help = "[select] trial table of the odd search")
p <- add_argument(p, "--even-trials", type = "character", help = "[select] trial table of the even search")
p <- add_argument(p, "--out", type = "character", help = "[select] output best_configs_<cohort>.json")
argv <- parse_args(p)

need <- function(...) for (a in c(...)) if (is.na(argv[[a]]) || !nzchar(argv[[a]]))
  stop("--", gsub("_", "-", a), " is required for --step ", argv$step)
SEED_U <- rbind(rep(0, 8),                                         # all weights 1
                c(0, 0.5, 0.5, 0, 0.5, 0.5, 0, 0),                 # Enformer, chromBPNet, TF, GPN-STAR x10
                c(0, 0.5, 0.5, 0, 0.5, log10(50) / 2, 0, 0))       # ... and GPN-STAR x50
N_SEED <- nrow(SEED_U)
BAND <- 0.005
U_COLS <- paste0("u_", CATS)
read_trials <- function(path)
  vroom(path, delim = "\t", col_types = cols(phase = col_character(), .default = col_double()), progress = FALSE)
W_COLS <- paste0("w_", CATS)

# ------------------------------------------------------------------ search
# The next GP-phase point: GPs fitted to the trials so far, then the maximum of the expected hypervolume improvement
next_gp_point <- function(U, auprc, complexity, step_seed) {
  set.seed(step_seed)
  n <- nrow(U)
  d <- ncol(U)
  D <- setNames(data.frame(U), CATS)
  # the noise variance by maximum likelihood (estimated nugget), then the same GP with it as observation noise, so
  # the GP predicts the noise-free AUPRC (a nugget model interpolates the observations)
  fit <- DiceKriging::km(~1, design = D, response = -auprc, covtype = "matern5_2", nugget.estim = TRUE,
                         lower = rep(0.1, d), upper = rep(10, d), control = list(trace = FALSE, multistart = 5))
  gp <- DiceKriging::km(~1, design = D, response = -auprc, covtype = "matern5_2",
                        noise.var = rep(fit@covariance@nugget, n), coef.trend = fit@trend.coef,
                        coef.cov = fit@covariance@range.val, coef.var = fit@covariance@sd2)
  cheap <- GPareto::fastfun(complexity, design = D, response = apply(U, 1, complexity))
  L <- cbind(-auprc, apply(U, 1, complexity))
  ref <- apply(L, 2, function(v) max(v) + 0.1 * (max(v) - mean(v)))
  front <- t(emoa::nondominated_points(t(L)))
  ehi <- function(x) GPareto::crit_EHI(x, model = list(gp, cheap), paretoFront = front,
                                       critcontrol = list(refPoint = ref, threshold = 1e-4, distance = "euclidean"))
  cand <- spacefillr::generate_sobol_owen_set(2048, d, seed = step_seed)
  v <- ehi(cand)
  starts <- cand[order(v, decreasing = TRUE)[1:5], , drop = FALSE]
  best <- list(par = starts[1, ], value = max(v))
  for (i in seq_len(nrow(starts))) {
    o <- optim(starts[i, ], function(x) -ehi(x), method = "L-BFGS-B", lower = 0, upper = 1, control = list(maxit = 50))
    if (-o$value > best$value) best <- list(par = o$par, value = -o$value)
  }
  list(u = pmin(pmax(best$par, 0), 1), ehi = best$value, nugget = fit@covariance@nugget, sd2 = fit@covariance@sd2)
}

search <- function(argv) {
  need("cohort", "parity", "train_dir", "test_dir", "gene_lof", "gnomad_maf", "gpn_star", "columns_dict", "trials")
  if (!(argv$parity %in% c("odd", "even"))) stop("--parity must be odd or even")
  if (argv$n_gp > 0 && N_SEED + argv$n_sobol <= length(CATS))
    stop("the Gaussian-process trials need more than ", length(CATS), " trials before them: use --n-sobol >= ",
         length(CATS) + 1 - N_SEED)
  in_parity <- CHROMS[(1:22) %% 2 == as.integer(argv$parity == "odd")]
  cd <- read_columns_dict(argv$columns_dict)
  glof <- read_gene_lof(argv$gene_lof)
  maf <- read_gnomad_maf(argv$gnomad_maf)
  gpn <- read_gpn_star(argv$gpn_star)
  t0 <- Sys.time()
  df <- read_training_set(argv$train_dir, argv$cohort, CHROMS, glof, maf)
  dft <- read_training_set(argv$test_dir, argv$cohort, CHROMS, glof, maf)
  bx <- build_X(df, cd, gpn)
  Xte <- build_X(dft, cd, gpn, bx$cols, bx$abscols)$X
  w <- sample_weights(df$label, df$pip)
  in_train <- df$`_chrom` %in% in_parity
  folds <- in_parity[in_parity %in% unique(dft$`_chrom`)]          # in-parity chromosomes with a test set
  if (!length(folds)) stop("no ", argv$parity, " chromosome has a test set")
  f2c <- category_map(bx$FEATS, cd)
  gcost <- 1 + log10(vapply(CATS, function(c) max(sum(f2c == c), 1), 0))
  complexity <- function(u) sum(gcost * 2 * u)                    # |log10 w| = 2u, every weight being >= 1
  message(sprintf("[%s %s] train n=%d features=%d folds=%s (loaded in %.0f s)", argv$cohort, argv$parity, nrow(df),
                  length(bx$FEATS), paste(folds, collapse = ","), as.numeric(difftime(Sys.time(), t0, units = "secs"))))

  objective <- function(u) {
    fw <- unname(feature_weights(setNames(as.list(10^(2 * u)), CATS), bx$FEATS, cd))
    params <- c(CONS, list(feature_weights = fw, allow_writing_files = FALSE))
    if (argv$threads > 0) params$thread_count <- as.numeric(argv$threads)
    ys <- c()
    ps <- c()
    for (j in folds) {
      tr <- in_train & df$`_chrom` != j
      te <- dft$`_chrom` == j
      m <- catboost::catboost.train(catboost::catboost.load_pool(bx$X[tr, , drop = FALSE], label = df$label[tr],
                                                                 weight = w[tr]), NULL, params = params)
      ps <- c(ps, predict_cbm(m, Xte[te, , drop = FALSE]))
      ys <- c(ys, dft$label[te])
    }
    if (length(unique(ys)) < 2) NA_real_ else auprc(ys, ps)
  }

  cols <- c("trial", "phase", U_COLS, W_COLS, "auprc", "complexity", "ehi", "nugget", "sd2", "seconds")
  done <- if (file.exists(argv$trials)) read_trials(argv$trials) else NULL
  n_total <- N_SEED + argv$n_sobol + argv$n_gp
  sobol <- spacefillr::generate_sobol_owen_set(max(argv$n_sobol, 1), length(CATS), seed = argv$seed)
  start <- if (is.null(done)) 0 else nrow(done)
  message(sprintf("[%s %s] %d trials done; target %d+%d+%d", argv$cohort, argv$parity, start, N_SEED, argv$n_sobol, argv$n_gp))
  for (trial in seq(start, length.out = max(n_total - start, 0))) {
    t1 <- Sys.time()
    diag <- list(ehi = NA, nugget = NA, sd2 = NA)
    if (trial < N_SEED) {
      phase <- "seed"
      u <- SEED_U[trial + 1, ]
    } else if (trial < N_SEED + argv$n_sobol) {
      phase <- "sobol"
      u <- sobol[trial - N_SEED + 1, ]
    } else {
      phase <- "gp"
      ok <- !is.na(done$auprc)
      g <- next_gp_point(as.matrix(done[ok, U_COLS]), done$auprc[ok], complexity, argv$seed + trial)
      u <- g$u
      diag <- g[c("ehi", "nugget", "sd2")]
    }
    row <- tibble(trial = trial, phase = phase, !!!setNames(as.list(u), U_COLS), !!!setNames(as.list(10^(2 * u)), W_COLS),
                  auprc = objective(u), complexity = complexity(u), ehi = diag$ehi, nugget = diag$nugget, sd2 = diag$sd2,
                  seconds = as.numeric(difftime(Sys.time(), t1, units = "secs")))[cols]
    vroom_write(row, argv$trials, delim = "\t", append = !is.null(done), col_names = is.null(done), progress = FALSE)
    done <- bind_rows(done, row)
    message(sprintf("  trial %3d [%-5s] AUPRC=%.5f complexity=%.2f (%.0f s)", trial, phase, row$auprc, row$complexity,
                    row$seconds))
  }
}

# ------------------------------------------------------------------ select
select_weights <- function(argv) {
  need("cohort", "odd_trials", "even_trials", "out")
  out <- list(cohort = argv$cohort)
  for (parity in c("odd", "even")) {
    t <- read_trials(argv[[paste0(parity, "_trials")]])
    t <- t[!is.na(t$auprc), ]
    if (!nrow(t)) next
    pool <- if (any(t$phase == "gp")) t[t$phase == "gp", ] else t
    best <- pool[which.max(pool$auprc), ]
    dominated <- vapply(seq_len(nrow(pool)), function(i)
      any(pool$auprc[-i] >= pool$auprc[i] & pool$complexity[-i] <= pool$complexity[i]), NA)
    band <- pool[!dominated & pool$auprc >= best$auprc - BAND, ]
    knee <- if (nrow(band)) band[which.min(band$complexity), ] else best
    entry <- function(r) list(auprc_in_parity = r$auprc, complexity = r$complexity,
                              weights = setNames(as.list(unlist(r[W_COLS])), CATS))
    out[[parity]] <- list(n_trials = nrow(t), best = entry(best), band_knee = entry(knee))
  }
  write_json(out, argv$out, auto_unbox = TRUE, pretty = TRUE, digits = NA)
  have <- intersect(c("odd", "even"), names(out))
  message(sprintf("%s: %s  %s", argv$cohort, if (length(have) == 2) "both parities" else
    paste0("only ", paste(have, collapse = ", "), " -- training needs both"),
    paste(sprintf("%s best AUPRC=%.4f", have, vapply(have, function(p) out[[p]]$best$auprc_in_parity, 0)), collapse = "  ")))
}

steps <- list(search = search, select = select_weights)
if (is.na(argv$step) || !(argv$step %in% names(steps))) stop("--step must be one of ", paste(names(steps), collapse = ", "))
invisible(steps[[argv$step]](argv))
