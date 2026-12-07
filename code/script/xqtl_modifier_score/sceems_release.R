#!/usr/bin/env Rscript
# sceems_release.R
#
# One-time conversion of the scEEMS data release's Python pickles into files R reads (scEEMS 2.0 R port; the
# shared code is in sceems_common.R):
#   MODELS_DIR/<cohort>/<model>_chr<N>.joblib  ->  OUT_DIR/<cohort>/<model>_chr<N>.cbm
#       the native CatBoost model that each pickled CatBoostClassifier carries as one bytes object
#   MODELS_DIR/<cohort>/feature_cols.pkl       ->  OUT_DIR/<cohort>/feature_cols.json   (cols, abscols, FEATS)
#   COLUMNS_DICT (columns_dict.pkl)            ->  OUT_DIR/columns_dict.json
# The pickles are downloads, so nothing in them is ever run: a model file is only searched for the bytes object
# that holds the CatBoost model, and the two other pickles are read by a reader that knows dicts, lists and
# strings only and stops at anything else. Every .cbm is checked by loading it and comparing its number of
# features with feature_cols.json. sceems_train.R writes retrained models in the same layout.
#
# usage: Rscript sceems_release.R --columns-dict FILE --out-dir DIR [--models-dir DIR [--cohorts C1,C2,...]]
#        without --models-dir only columns_dict.json is written (a release without the published models)

.d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
source(file.path(.d, "sceems_common.R"))
suppressPackageStartupMessages(library(argparser))

p <- arg_parser("Convert the scEEMS release's pickled models and column lists into files R reads")
p <- add_argument(p, "--models-dir", type = "character", default = "",
                  help = "the release's model_training/models (one directory of models per cohort); optional")
p <- add_argument(p, "--columns-dict", type = "character",
                  help = "the release's model_training/columns_dict/columns_dict.pkl")
p <- add_argument(p, "--out-dir", type = "character", help = "output directory")
p <- add_argument(p, "--cohorts", type = "character", default = "",
                  help = "comma-separated cohorts to convert (default: every directory in --models-dir)")
argv <- parse_args(p)
for (a in c("columns_dict", "out_dir"))
  if (is.na(argv[[a]])) stop("--", gsub("_", "-", a), " is required")

# ------------------------------------------------------------------ plain-data pickles
# A Python dict, list or str pickled with protocol 2-5, read without unpickling: only the opcodes a pickler
# writes for those types are accepted, and any other (a class or function reference, a call, ...) stops with
# an error. dict -> named list, list -> list, str -> character(1).
read_plain_pickle <- function(path) {
  x <- readBin(path, "raw", file.size(path))
  pos <- 1L
  stack <- list()
  marks <- integer()
  memo <- list()
  take <- function(n) {
    if (pos + n - 1L > length(x)) stop(path, ": truncated pickle")
    b <- x[pos:(pos + n - 1L)]
    pos <<- pos + n
    b
  }
  uint <- function(n) sum(as.numeric(take(n)) * 256^(seq_len(n) - 1L))
  utf8 <- function(n) {
    s <- rawToChar(take(n))
    Encoding(s) <- "UTF-8"
    s
  }
  push <- function(v) stack[[length(stack) + 1L]] <<- v
  pop <- function() {
    v <- stack[[length(stack)]]
    stack[[length(stack)]] <<- NULL
    v
  }
  pop_mark <- function() {
    m <- marks[length(marks)]
    marks <<- marks[-length(marks)]
    items <- stack[seq_along(stack) > m]
    stack <<- stack[seq_len(m)]
    items
  }
  # a memoized dict or list would be copied before it is filled, so only strings may be referenced twice
  memo_get <- function(i) {
    v <- memo[[i + 1L]]
    if (!is.character(v)) stop(path, ": a dict or list referenced twice is not supported")
    v
  }
  set_items <- function(d, items) {
    for (k in seq(1L, length(items), by = 2L)) {
      if (!is.character(items[[k]])) stop(path, ": only string dict keys are supported")
      d[[items[[k]]]] <- items[[k + 1L]]
    }
    d
  }
  repeat {
    op <- sprintf("%02x", as.integer(take(1L)))
    if (op == "2e") break                                          # STOP
    switch(op,
      "80" = take(1L),                                             # PROTO
      "95" = take(8L),                                             # FRAME
      "7d" = push(setNames(list(), character())),                  # EMPTY_DICT
      "5d" = push(list()),                                         # EMPTY_LIST
      "28" = marks <- c(marks, length(stack)),                     # MARK
      "8c" = push(utf8(uint(1L))),                                 # SHORT_BINUNICODE
      "58" = push(utf8(uint(4L))),                                 # BINUNICODE
      "94" = memo[[length(memo) + 1L]] <- stack[[length(stack)]],  # MEMOIZE
      "71" = memo[[uint(1L) + 1L]] <- stack[[length(stack)]],      # BINPUT
      "72" = memo[[uint(4L) + 1L]] <- stack[[length(stack)]],      # LONG_BINPUT
      "68" = push(memo_get(uint(1L))),                             # BINGET
      "6a" = push(memo_get(uint(4L))),                             # LONG_BINGET
      "61" = { v <- pop(); push(c(pop(), list(v))) },              # APPEND
      "65" = { items <- pop_mark(); push(c(pop(), items)) },       # APPENDS
      "73" = { v <- pop(); k <- pop(); push(set_items(pop(), list(k, v))) },  # SETITEM
      "75" = { items <- pop_mark(); push(set_items(pop(), items)) },          # SETITEMS
      stop(path, ": pickle opcode 0x", op, " is not plain data; refusing to read it"))
  }
  if (length(stack) != 1L) stop(path, ": malformed pickle")
  stack[[1L]]
}

# A pickled dict of lists of strings as a named list of character vectors
read_string_lists <- function(path) {
  d <- read_plain_pickle(path)
  ok <- is.list(d) && !is.null(names(d)) &&
    all(vapply(d, function(v) is.list(v) && all(vapply(v, is.character, NA)), NA))
  if (!ok) stop(path, ": expected a dict of lists of strings")
  lapply(d, function(v) as.character(unlist(v)))
}

# ------------------------------------------------------------------ models
# The CatBoost model inside a pickled CatBoostClassifier: the bytes object (BINBYTES, opcode 0x42 + 4-byte length,
# or BINBYTES8, 0x8e + 8-byte length, both little-endian) whose payload starts with CatBoost's "CBM1" signature.
# A "CBM1" found inside another candidate's payload is model data, not a second model.
cbm_from_joblib <- function(path) {
  x <- readBin(path, "raw", file.size(path))
  le <- function(b) sum(as.numeric(b) * 256^(seq_along(b) - 1L))
  cand <- NULL
  for (s in grepRaw(charToRaw("CBM1"), x, fixed = TRUE, all = TRUE)) {
    n <- c(if (s > 5 && x[s - 5] == as.raw(0x42)) le(x[(s - 4):(s - 1)]),
           if (s > 9 && x[s - 9] == as.raw(0x8e)) le(x[(s - 8):(s - 1)]))
    n <- n[s + n - 1 <= length(x)]
    if (length(n)) cand <- rbind(cand, cbind(start = s, end = s + n - 1))
  }
  if (!is.null(cand)) {
    inside <- vapply(seq_len(nrow(cand)), function(i)
      any(cand[-i, "start"] < cand[i, "start"] & cand[i, "end"] <= cand[-i, "end"]), NA)
    cand <- cand[!inside, , drop = FALSE]
  }
  if (is.null(cand) || nrow(cand) != 1L)
    stop(path, ": expected one CatBoost model in the pickle, found ", if (is.null(cand)) 0 else nrow(cand))
  x[cand[1, "start"]:cand[1, "end"]]
}

# ------------------------------------------------------------------ convert
cohorts <- if (!nzchar(argv$models_dir)) character() else if (nzchar(argv$cohorts))
  strsplit(argv$cohorts, ",", fixed = TRUE)[[1]] else list.dirs(argv$models_dir, full.names = FALSE, recursive = FALSE)
if (nzchar(argv$models_dir) && !length(cohorts)) stop("no cohort directories in ", argv$models_dir)
dir.create(argv$out_dir, recursive = TRUE, showWarnings = FALSE)

cd <- read_string_lists(argv$columns_dict)
write_string_lists(cd, file.path(argv$out_dir, "columns_dict.json"))
message("columns_dict.json: ", length(cd), " groups, ", sum(lengths(cd)), " columns")

for (cohort in cohorts) {
  src <- file.path(argv$models_dir, cohort)
  dst <- file.path(argv$out_dir, cohort)
  dir.create(dst, showWarnings = FALSE)
  write_string_lists(read_string_lists(file.path(src, "feature_cols.pkl")), file.path(dst, "feature_cols.json"))
  fc <- read_feature_cols(file.path(dst, "feature_cols.json"))
  jobs <- list.files(src, "_chr[0-9]+[.]joblib$")
  if (!length(jobs)) stop("no <model>_chr<N>.joblib files in ", src)
  for (f in jobs) {
    out <- file.path(dst, sub("[.]joblib$", ".cbm", f))
    writeBin(cbm_from_joblib(file.path(src, f)), out)
    nf <- nrow(catboost::catboost.get_feature_importance(load_cbm(out)))
    if (nf != length(fc$FEATS)) stop(out, ": ", nf, " features, but feature_cols.json lists ", length(fc$FEATS))
  }
  message(cohort, ": ", length(jobs), " models, ", length(fc$FEATS), " features")
}
