# sceems_common.R
#
# Shared code of the scEEMS 2.0 R scripts in this directory (sceems_training_sets.R, sceems_train.R,
# sceems_weight_search.R, sceems_featurize.R): the feature matrix every model is trained on
# and scored with, the CatBoost settings, readers for the tables of the data release, and AUPRC. It is the R
# port of scEEMS shared/featurize.py (github.com/daklab/scEEMS, commit 35f1cd3), so that, as upstream, a model
# is always scored on the feature matrix it was trained on. scEEMS is MIT-licensed (Copyright (c) 2024-2025 scEEMS
# Authors); its license is in LICENSE.scEEMS next to these scripts. Each script sources this file from its own directory:
#
#   .d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
#   source(file.path(.d, "sceems_common.R"))
#
# Feature contract (4,840 features, in this order):
#   1. the columns_dict groups distance, ABC, celltype, baseline, chrombpnet_positive, diff and tf_positive
#      (minus distance_TSS and abs_distance_TSS), then length_diff, is_SNP, is_indel, is_insertion,
#      is_deletion, gene_lof and gnomad_MAF;
#   2. absolute values of the diff (Enformer), tf_positive and chrombpnet_positive columns; infinite and
#      missing values set to 0;
#   3. gpn_star_llr = |GPN-STAR log-likelihood ratio|, appended last and left missing (CatBoost's missing
#      value) for variants without a score; GPN-STAR scores only SNVs.
# is_insertion is 1 when length_diff = len(REF) - len(ALT) > 0 and is_deletion when it is < 0, so the two names
# are swapped relative to their meaning. The published models were trained this way; both columns are in the
# variant_type category, so category weights are unaffected.
#
# Model layout, shared by the converted published models (sceems_release.py) and retrained ones (sceems_train.R):
#   MODEL_DIR/<model>_chr<N>.cbm   one model per held-out chromosome; <model> is one of MODELS
#   MODEL_DIR/feature_cols.json    cols and abscols (compute_cols) and FEATS, the order the models were trained on

suppressPackageStartupMessages({
  library(arrow)
  library(dplyr)
  library(vroom)
  library(jsonlite)
})

# ------------------------------------------------------------------ feature contract and settings
SUBSET_KEYS <- c("distance", "ABC", "celltype", "baseline", "chrombpnet_positive", "diff", "tf_positive")
VARFEAT <- c("length_diff", "is_SNP", "is_indel", "is_insertion", "is_deletion", "gene_lof", "gnomad_MAF")
ABS_KEYS <- c("diff", "tf_positive", "chrombpnet_positive")
DROP_COLS <- c("abs_distance_TSS", "distance_TSS")
# columns that are never features (variant_id and gene_id stay in the frame as row keys)
META <- c("variant_id", "pip", "CHR", "BP", "REF", "ALT", "SNP", "label", "weight", "_chrom", "gene_id")
VARTYPE <- c("is_SNP", "is_indel", "is_insertion", "is_deletion", "length_diff")
CATS <- c("CRE", "Enformer", "chromBPNet", "ABC", "TF", "abs_gpn", "gene_lof", "variant_type")
NULL_WEIGHTS <- setNames(as.list(rep(1, length(CATS))), CATS)
GPN_COL <- "gpn_star_llr"
SEED <- 9448
CHROMS <- paste0("chr", 1:22)
MODELS <- c("weighted_full", "unweighted_full", "weighted_restricted")

# CatBoost settings, fixed for every model; only the feature-category weights are tuned
CONS <- list(depth = 5, iterations = 1000, learning_rate = 0.03, l2_leaf_reg = 5, min_data_in_leaf = 10,
             bagging_temperature = 1, leaf_estimation_method = "Newton", leaf_estimation_iterations = 10,
             loss_function = "Logloss", random_seed = SEED, logging_level = "Silent")

# ------------------------------------------------------------------ readers
# Gene constraint (GeneBayes, Zeng et al. 2024, Supplementary Table 1): gene_id, gene_lof = log2(post_mean)
read_gene_lof <- function(xlsx) {
  x <- readxl::read_excel(xlsx, sheet = "Supplementary Table 1")
  tibble(gene_id = x$ensg, gene_lof = log2(x$post_mean))
}

# gnomAD allele frequency per variant (variant_id, gnomad_MAF) of the given chromosomes, from a directory of
# gnomad_MAF_<chrom>.tsv (the data release) or from one TSV (sceems_featurize.R --step gnomad)
read_gnomad_maf <- function(path, chroms = CHROMS) {
  files <- if (dir.exists(path)) file.path(path, paste0("gnomad_MAF_", chroms, ".tsv")) else path
  m <- bind_rows(lapply(files[file.exists(files)], function(f)
    vroom(f, delim = "\t", col_select = c("variant_id", "gnomad_MAF"),
          col_types = cols(variant_id = col_character(), gnomad_MAF = col_double(), .default = col_skip()),
          progress = FALSE)))
  if (!dir.exists(path)) m <- m[sub(":.*", "", m$variant_id) %in% chroms, ]
  m
}

# Signed GPN-STAR LLR per variant (variant_id, gpn_star_llr), optionally of one chromosome. Upstream reads the
# table into a Python dict, which keeps the last of duplicated variant_ids, so the last row is kept here too.
read_gpn_star <- function(parquet, chrom = NULL) {
  g <- read_parquet(parquet, col_select = c("variant_id", all_of(GPN_COL)))
  if (!is.null(chrom)) g <- g[startsWith(g$variant_id, paste0(chrom, ":")), ]
  g[!duplicated(g$variant_id, fromLast = TRUE), ]
}

read_columns_dict <- function(json) fromJSON(json, simplifyVector = TRUE)

read_feature_cols <- function(json) {
  fc <- fromJSON(json, simplifyVector = TRUE)
  stopifnot(setequal(names(fc), c("cols", "abscols", "FEATS")), identical(fc$FEATS, c(fc$cols, GPN_COL)))
  fc
}

# A named list of character vectors as a JSON object of arrays (a length-1 vector stays an array)
write_string_lists <- function(x, path) write_json(x, path, pretty = TRUE)

# Order of Python's sorted(key=natural_key): digit runs compare as numbers, other runs as strings by code point
# (radix sorts in the C locale), and a path that is a prefix of another comes first
natural_order <- function(paths) {
  if (!length(paths)) return(integer())
  parts <- regmatches(paths, gregexpr("[0-9]+|[^0-9]+", paths))
  keys <- lapply(seq_len(max(lengths(parts))), function(i) {
    k <- vapply(parts, function(p) if (i <= length(p)) p[i] else "", "")
    num <- suppressWarnings(as.numeric(k))
    if (all(!is.na(num) | k == "")) ifelse(k == "", -Inf, num) else k
  })
  do.call(order, c(keys, method = "radix"))
}

# Files of a train/test data set: COHORT_DIR/annotated_data_<cohort>_<chrom>.parquet, each a file or a directory
# of parts, in natural order (chromosome, then part); this is also the row order the published models were
# trained on. Chromosomes without a file are skipped (e.g. microglia has no chr21 test set).
table_files <- function(cohort_dir, cohort, chroms) {
  files <- character()
  for (ch in chroms) {
    d <- file.path(cohort_dir, sprintf("annotated_data_%s_%s.parquet", cohort, ch))
    if (dir.exists(d)) files <- c(files, list.files(d, "[.]parquet$", recursive = TRUE, full.names = TRUE))
    else if (file.exists(d)) files <- c(files, d)
  }
  files[natural_order(files)]
}

read_tables <- function(files) {
  bind_rows(lapply(files, function(f) {
    t <- read_parquet(f)
    t[["__null_dask_index__"]] <- NULL
    t
  }))
}

# ------------------------------------------------------------------ features of variant-gene pairs
# _chrom, length_diff, is_SNP, is_indel, is_insertion, is_deletion from variant_id (chr:pos:ref:alt)
make_variant_features <- function(df) {
  p <- strsplit(df$variant_id, ":", fixed = TRUE)
  ld <- nchar(vapply(p, `[`, "", 3)) - nchar(vapply(p, `[`, "", 4))
  df$`_chrom` <- vapply(p, `[`, "", 1)
  df$length_diff <- ld
  df$is_SNP <- as.integer(ld == 0)
  df$is_indel <- as.integer(ld != 0)
  df$is_insertion <- as.integer(ld > 0)
  df$is_deletion <- as.integer(ld < 0)
  df
}

# Add the variant features, gene_lof and gnomad_MAF to a frame of variant-gene pairs; missing gene_lof and
# gnomad_MAF are set to their median over the frame, or to `fill` (list(gene_lof =, gnomad_MAF =)) when the frame
# is one part of a larger set whose medians were computed beforehand (fill_values())
attach_aux <- function(df, glof, maf, fill = NULL) {
  df$variant_id <- as.character(df$variant_id)
  df$gene_id <- as.character(df$gene_id)
  df <- make_variant_features(df) |>
    left_join(glof, by = "gene_id", relationship = "many-to-one") |>
    left_join(maf, by = "variant_id", relationship = "many-to-one")
  if (is.null(fill)) fill <- fill_values(df$gene_lof, df$gnomad_MAF)
  df$gene_lof[is.na(df$gene_lof)] <- fill$gene_lof
  df$gnomad_MAF[is.na(df$gnomad_MAF)] <- fill$gnomad_MAF
  df
}

fill_values <- function(gene_lof, gnomad_MAF)
  list(gene_lof = median(gene_lof, na.rm = TRUE), gnomad_MAF = median(gnomad_MAF, na.rm = TRUE))

# A train/test data set of one cohort for the given chromosomes with attach_aux() applied (empty if no file)
read_training_set <- function(cohort_dir, cohort, chroms, glof, maf) {
  files <- table_files(cohort_dir, cohort, chroms)
  if (!length(files)) return(tibble())
  attach_aux(read_tables(files), glof, maf)
}

# ------------------------------------------------------------------ feature matrix
# The feature columns present (in contract order) and the subset that is absolute-valued
compute_cols <- function(columns, column_dict) {
  x <- setdiff(columns, META)
  cols <- unlist(lapply(SUBSET_KEYS, function(k) { v <- column_dict[[k]]; v[v %in% x] }), use.names = FALSE)
  for (vf in VARFEAT) if (vf %in% x && !(vf %in% cols)) cols <- c(cols, vf)
  cols <- cols[!(cols %in% DROP_COLS)]
  abscols <- unlist(lapply(ABS_KEYS, function(k) { v <- column_dict[[k]]; v[v %in% x & v %in% cols] }),
                    use.names = FALSE)
  list(cols = cols, abscols = abscols)
}

# Columns in `cols` order (absent ones 0), factors -> numbers, inf -> 0, abs() on abscols, NA -> 0
make_X <- function(df, cols, abscols) {
  X <- matrix(0, nrow(df), length(cols), dimnames = list(NULL, cols))
  for (j in which(cols %in% names(df))) {
    v <- df[[cols[j]]]
    if (is.factor(v)) v <- suppressWarnings(as.numeric(as.character(v)))
    X[, j] <- as.numeric(v)
  }
  X[is.infinite(X)] <- 0
  a <- which(cols %in% abscols)
  X[, a] <- abs(X[, a])
  X[is.na(X)] <- 0
  X
}

# The feature matrix (columns FEATS = cols + gpn_star_llr). Scoring passes the cols and abscols saved with the
# models (feature_cols.json) so the column order is the one they were trained on.
build_X <- function(df, column_dict, gpn, cols = NULL, abscols = NULL) {
  if (is.null(cols)) {
    cc <- compute_cols(names(df), column_dict)
    cols <- cc$cols
    abscols <- cc$abscols
  }
  X <- cbind(make_X(df, cols, abscols), abs(gpn[[GPN_COL]][match(df$variant_id, gpn$variant_id)]))
  colnames(X)[ncol(X)] <- GPN_COL
  list(X = X, FEATS = c(cols, GPN_COL), cols = cols, abscols = abscols)
}

# ------------------------------------------------------------------ weights
# Negatives 1; positive i gets pip_i * N_neg / sum(pip of positives), so both classes carry equal total weight
sample_weights <- function(label, pip) {
  nneg <- sum(label == 0)
  tot <- sum(pip[label == 1])
  pct <- if (tot > 0) nneg / tot else 1
  ifelse(label == 0, 1, pip * pct)
}

# feature -> one of CATS (features outside them keep weight 1); a later category wins, as in upstream's dict
category_map <- function(FEATS, column_dict) {
  keep <- function(v) v[v %in% FEATS]
  catf <- list(CRE = keep(column_dict$celltype), Enformer = keep(column_dict$diff),
               chromBPNet = keep(column_dict$chrombpnet_positive), ABC = keep(column_dict$ABC),
               TF = keep(column_dict$tf_positive), abs_gpn = GPN_COL, gene_lof = keep("gene_lof"),
               variant_type = keep(VARTYPE))
  m <- character()
  for (cat in names(catf)) m[catf[[cat]]] <- cat
  m
}

# Per-feature CatBoost weights (named, in FEATS order) from category weights, e.g. a "weights" entry of
# best_configs_<cohort>.json; pass unname() of it as CatBoost's feature_weights
feature_weights <- function(weights, FEATS, column_dict) {
  f2c <- category_map(FEATS, column_dict)
  vapply(FEATS, function(f) {
    cat <- unname(f2c[f])
    if (is.na(cat) || is.null(weights[[cat]])) 1 else as.numeric(weights[[cat]])
  }, 0)
}

# ------------------------------------------------------------------ models
model_file <- function(model_dir, model, chrom) file.path(model_dir, sprintf("%s_%s.cbm", model, chrom))

# A saved model, checked against the number of features in its feature_cols.json: CatBoost refuses a feature matrix
# narrower than the model but scores a wider one by column position without complaint. catboost.load_model prints
# CatBoost's warnings about the published models' saved parameters (~155 KB each) to stdout; they do not affect
# predictions, so they are captured and dropped
load_cbm <- function(path, n_features) {
  m <- NULL
  invisible(utils::capture.output(m <- catboost::catboost.load_model(path)))
  nf <- nrow(catboost::catboost.get_feature_importance(m))
  if (nf != n_features) stop(path, ": ", nf, " features, but feature_cols.json lists ", n_features)
  m
}

predict_cbm <- function(model, X)
  catboost::catboost.predict(model, catboost::catboost.load_pool(X), prediction_type = "Probability")

# Area under the precision-recall curve as average precision (sklearn's average_precision_score)
auprc <- function(label, p)
  yardstick::average_precision_vec(factor(label, levels = c(1, 0)), p, event_level = "first")
