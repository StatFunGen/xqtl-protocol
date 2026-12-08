#!/usr/bin/env Rscript
# sceems_train.R
#
# scEEMS 2.0 model training and evaluation (R port of scEEMS 5_model_training: train_loco.py,
# evaluate_auprc.py and evaluate_published_models.py; the shared feature code is in sceems_common.R).
#
# Steps (--step):
#   train               leave-one-chromosome-out (LOCO) training for one cohort and one held-out chromosome: the
#                       three models of the manuscript, trained on the other 21 chromosomes,
#                         weighted_full        train data,            selected category weights (scEEMS)
#                         unweighted_full      train data,            every category weight 1
#                         weighted_restricted  train_restricted data, selected category weights
#                       A held-out odd chromosome uses the weights selected on the even chromosomes and vice
#                       versa (--weights, best_configs_<cohort>.json). Writes MODEL_DIR/<model>_<chrom>.cbm and
#                       MODEL_DIR/feature_cols.json, and, if the chromosome has a test set, its predictions
#                       TEST_PRED_DIR/test_pred_<chrom>.parquet.
#   evaluate            pooled held-out AUPRC of the three models from TEST_PRED_DIR/test_pred_chr*.parquet (all
#                       variants and SNVs only), the mean of the per-chromosome AUPRCs, and paired bootstrap 95%
#                       confidence intervals of AUPRC(weighted_full) - AUPRC(comparison model):
#                       TEST_PRED_DIR/auprc.json.
#   evaluate_published  score every chromosome's test set with the models in MODEL_DIR (e.g. the published models
#                       converted by sceems_release.py) into TEST_PRED_DIR/test_pred_<chrom>.parquet, then as
#                       evaluate. No training.
# Missing gene_lof and gnomad_MAF are filled with their median over the frame being built: the 21 training
# chromosomes when training, each chromosome's test set when scoring the published models (as upstream).

.d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
source(file.path(.d, "sceems_common.R"))
suppressPackageStartupMessages(library(argparser))

p <- arg_parser("scEEMS model training and evaluation (see --step)")
p <- add_argument(p, "--step", type = "character", help = "train, evaluate or evaluate_published")
p <- add_argument(p, "--cohort", type = "character", help = "cohort, e.g. Mic_mega_eQTL (data file names use it)")
p <- add_argument(p, "--chrom", type = "character", help = "[train] held-out chromosome, e.g. chr7 or 7")
p <- add_argument(p, "--train-dir", type = "character",
                  help = "[train] directory of annotated_data_<cohort>_<chrom>.parquet training tables")
p <- add_argument(p, "--train-restricted-dir", type = "character", default = "",
                  help = "[train] same for the restricted training tables (no weighted_restricted model if empty)")
p <- add_argument(p, "--test-dir", type = "character",
                  help = "[train, evaluate_published] directory of the annotated_data_<cohort>_<chrom>.parquet test tables")
p <- add_argument(p, "--gene-lof", type = "character", help = "[train, evaluate_published] GeneBayes gene constraint xlsx")
p <- add_argument(p, "--gnomad-maf", type = "character",
                  help = "[train, evaluate_published] gnomAD frequencies: directory of gnomad_MAF_<chrom>.tsv or one TSV")
p <- add_argument(p, "--gpn-star", type = "character", help = "[train, evaluate_published] GPN-STAR scores parquet")
p <- add_argument(p, "--columns-dict", type = "character",
                  help = "[train, evaluate_published] columns_dict.json (sceems_release.py)")
p <- add_argument(p, "--weights", type = "character", help = "[train] best_configs_<cohort>.json category weights")
p <- add_argument(p, "--model-dir", type = "character",
                  help = "[train] output, [evaluate_published] input: <model>_<chrom>.cbm and feature_cols.json")
p <- add_argument(p, "--test-pred-dir", type = "character",
                  help = "test_pred_<chrom>.parquet: [train, evaluate_published] output, [evaluate] input; also auprc.json")
p <- add_argument(p, "--n-boot", type = "numeric", default = 2000,
                  help = "[evaluate, evaluate_published] bootstrap resamples for the AUPRC difference CIs (0: none)")
p <- add_argument(p, "--threads", type = "numeric", default = 0, help = "[train] CatBoost threads (0: all cores)")
argv <- parse_args(p)

need <- function(...) for (a in c(...)) if (is.na(argv[[a]]) || !nzchar(argv[[a]]))
  stop("--", gsub("_", "-", a), " is required for --step ", argv$step)
chrom_name <- function(x) paste0("chr", sub("^chr", "", x))

# ------------------------------------------------------------------ evaluate
# Average precision over rows with a prediction (and in mask); NA if only one class is present
ap_rows <- function(y, p, mask = TRUE) {
  m <- !is.na(p) & mask
  if (length(unique(y[m])) > 1) auprc(y[m], p[m]) else NA_real_
}

evaluate <- function(test_pred_dir, cohort, n_boot) {
  files <- list.files(test_pred_dir, "^test_pred_chr[0-9]+[.]parquet$", full.names = TRUE)
  if (!length(files)) stop("no test_pred_chr*.parquet in ", test_pred_dir)
  df <- bind_rows(lapply(files[natural_order(files)], read_parquet))
  y <- as.integer(df$y_true)
  snv <- as.logical(df$is_snv)
  pred <- function(m) df[[paste0("pred_", m)]]
  per_model <- function(f) setNames(lapply(MODELS, f), MODELS)
  res <- list(cohort = cohort, n_chromosomes = length(files), n_test = nrow(df), n_pos = sum(y), n_snv = sum(snv),
              n_boot = n_boot,
              pooled_auprc = per_model(function(m) ap_rows(y, pred(m))),
              pooled_auprc_snv = per_model(function(m) ap_rows(y, pred(m), snv)),
              mean_per_chr_auprc = per_model(function(m) {
                v <- vapply(split(seq_len(nrow(df)), df$chrom), function(i) ap_rows(y[i], pred(m)[i]), 0)
                if (all(is.na(v))) NA_real_ else mean(v, na.rm = TRUE)
              }))
  if (n_boot > 0) {
    set.seed(SEED)
    boot_ci <- function(a, b, snv_only) {
      pa <- pred(a)
      pb <- pred(b)
      idx <- which(!is.na(pa) & !is.na(pb) & (!snv_only | snv))
      d <- numeric()
      for (k in seq_len(n_boot)) {
        s <- idx[sample.int(length(idx), length(idx), replace = TRUE)]
        if (length(unique(y[s])) < 2) next
        d <- c(d, auprc(y[s], pa[s]) - auprc(y[s], pb[s]))
      }
      ci <- unname(quantile(d, c(0.025, 0.975)))
      list(delta = mean(d), ci = ci, significant = ci[1] > 0 || ci[2] < 0, n = length(idx))
    }
    res$bootstrap_ci <- list()
    for (b in c("unweighted_full", "weighted_restricted"))
      res$bootstrap_ci[[paste0("weighted_full_vs_", b)]] <-
        list(overall = boot_ci("weighted_full", b, FALSE), snv = boot_ci("weighted_full", b, TRUE))
  }
  write_json(res, file.path(test_pred_dir, "auprc.json"), auto_unbox = TRUE, pretty = TRUE, digits = NA)
  message(sprintf("[%s] pooled AUPRC (%d pairs, %d positives): %s", cohort, nrow(df), sum(y),
                  paste(sprintf("%s %.4f", MODELS, unlist(res$pooled_auprc)), collapse = ", ")))
}

test_predictions <- function(dft, chrom, X, predict_model) {
  out <- tibble(chrom = chrom, variant_id = dft$variant_id, gene_id = dft$gene_id, y_true = dft$label,
                is_snv = dft$is_SNP)
  for (m in MODELS) out[[paste0("pred_", m)]] <- predict_model(m, X)
  out
}

# ------------------------------------------------------------------ train
train <- function(argv) {
  need("cohort", "chrom", "train_dir", "test_dir", "gene_lof", "gnomad_maf", "gpn_star", "columns_dict",
       "weights", "model_dir", "test_pred_dir")
  held <- chrom_name(argv$chrom)
  train_chroms <- setdiff(CHROMS, held)
  cfg <- fromJSON(argv$weights, simplifyVector = FALSE)
  weights <- if (as.integer(sub("chr", "", held)) %% 2 == 1) cfg$even$best$weights else cfg$odd$best$weights
  cd <- read_columns_dict(argv$columns_dict)
  glof <- read_gene_lof(argv$gene_lof)
  maf <- read_gnomad_maf(argv$gnomad_maf)
  gpn <- read_gpn_star(argv$gpn_star)
  t0 <- Sys.time()
  elapsed <- function() sprintf("%.0f s", as.numeric(difftime(Sys.time(), t0, units = "secs")))

  df <- read_training_set(argv$train_dir, argv$cohort, train_chroms, glof, maf)
  if (!nrow(df)) stop("no training tables for ", argv$cohort, " in ", argv$train_dir)
  cc <- compute_cols(names(df), cd)
  FEATS <- c(cc$cols, GPN_COL)
  dir.create(argv$model_dir, recursive = TRUE, showWarnings = FALSE)
  dir.create(argv$test_pred_dir, recursive = TRUE, showWarnings = FALSE)
  tmp <- tempfile("feature_cols", tmpdir = argv$model_dir, fileext = ".json")   # 22 jobs write the same file
  write_string_lists(list(cols = cc$cols, abscols = cc$abscols, FEATS = FEATS), tmp)
  file.rename(tmp, file.path(argv$model_dir, "feature_cols.json"))
  X <- build_X(df, cd, gpn, cc$cols, cc$abscols)$X
  message(sprintf("[%s %s] train n=%d features=%d (%s)", argv$cohort, held, nrow(df), length(FEATS), elapsed()))

  fit <- function(category_weights, X, label, pip) {
    params <- c(CONS, list(feature_weights = unname(feature_weights(category_weights, FEATS, cd)),
                           allow_writing_files = FALSE))              # no catboost_info/ in the working directory
    if (argv$threads > 0) params$thread_count <- as.numeric(argv$threads)
    catboost::catboost.train(catboost::catboost.load_pool(X, label = label, weight = sample_weights(label, pip)),
                             NULL, params = params)
  }
  models <- list(unweighted_full = fit(NULL_WEIGHTS, X, df$label, df$pip),
                 weighted_full = fit(weights, X, df$label, df$pip))
  if (nzchar(argv$train_restricted_dir)) {
    dfr <- read_training_set(argv$train_restricted_dir, argv$cohort, train_chroms, glof, maf)
    if (nrow(dfr) && sum(dfr$label))
      models$weighted_restricted <- fit(weights, build_X(dfr, cd, gpn, cc$cols, cc$abscols)$X, dfr$label, dfr$pip)
  }
  for (m in names(models)) catboost::catboost.save_model(models[[m]], model_file(argv$model_dir, m, held))
  message(sprintf("[%s %s] saved %s (%s)", argv$cohort, held, paste(names(models), collapse = ", "), elapsed()))

  dft <- read_training_set(argv$test_dir, argv$cohort, held, glof, maf)
  if (!nrow(dft)) return(message(sprintf("[%s %s] no test set", argv$cohort, held)))
  Xte <- build_X(dft, cd, gpn, cc$cols, cc$abscols)$X
  out <- test_predictions(dft, held, Xte, function(m, X)
    if (m %in% names(models)) predict_cbm(models[[m]], X) else NA_real_)
  write_parquet(out, file.path(argv$test_pred_dir, sprintf("test_pred_%s.parquet", held)))
  message(sprintf("[%s %s] scored %d test pairs (%s)", argv$cohort, held, nrow(out), elapsed()))
}

# ------------------------------------------------------------------ evaluate_published
evaluate_published <- function(argv) {
  need("cohort", "test_dir", "gene_lof", "gnomad_maf", "gpn_star", "columns_dict", "model_dir", "test_pred_dir")
  cd <- read_columns_dict(argv$columns_dict)
  fc <- read_feature_cols(file.path(argv$model_dir, "feature_cols.json"))
  glof <- read_gene_lof(argv$gene_lof)
  gpn <- read_gpn_star(argv$gpn_star)
  gpn_chrom <- sub(":.*", "", gpn$variant_id)
  dir.create(argv$test_pred_dir, recursive = TRUE, showWarnings = FALSE)
  for (ch in CHROMS) {
    dft <- read_training_set(argv$test_dir, argv$cohort, ch, glof, read_gnomad_maf(argv$gnomad_maf, ch))
    if (!nrow(dft)) {
      message(sprintf("[%s %s] no test set", argv$cohort, ch))
      next
    }
    X <- build_X(dft, cd, gpn[gpn_chrom == ch, ], fc$cols, fc$abscols)$X
    out <- test_predictions(dft, ch, X, function(m, X) {
      f <- model_file(argv$model_dir, m, ch)                     # a retrained set may lack weighted_restricted
      if (file.exists(f)) predict_cbm(load_cbm(f, length(fc$FEATS)), X) else NA_real_
    })
    write_parquet(out, file.path(argv$test_pred_dir, sprintf("test_pred_%s.parquet", ch)))
    message(sprintf("[%s %s] scored %d test pairs", argv$cohort, ch, nrow(out)))
  }
  evaluate(argv$test_pred_dir, argv$cohort, argv$n_boot)
}

evaluate_step <- function(argv) {
  need("cohort", "test_pred_dir")
  evaluate(argv$test_pred_dir, argv$cohort, argv$n_boot)
}
steps <- list(train = train, evaluate = evaluate_step, evaluate_published = evaluate_published)
if (is.na(argv$step) || !(argv$step %in% names(steps))) stop("--step must be one of ", paste(names(steps), collapse = ", "))
invisible(steps[[argv$step]](argv))
