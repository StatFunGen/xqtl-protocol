#!/usr/bin/env Rscript
# sceems_training_sets.R
#
# scEEMS 2.0 training and test sets from your own fine-mapping (R port of scEEMS 1_process_datasets/get_vars_pips.R
# and 4_create_training_data/create_training_datasets.py; shared code in sceems_common.R). The variant-gene pairs are
# selected first, so that only they are featurized (sceems_featurize.R), not every variant of every cis window.
#
# Steps (--step):
#   select    from pecotmr QtlFineMappingResult files, the fits of one context (cell type): for each gene, the PIP of
#             every variant of its fit and its 95% credible sets, then
#               positives  train             PIP > 0.05 in a 95% credible set whose top variant has PIP > 0.10, and
#                                            PIP > 0.50 outside any credible set
#                          train_restricted  PIP > 0.90 in a 95% credible set
#                          test              PIP >= 0.90
#               negatives  for each gene, --npr per positive among its variants with PIP < 0.01 of the same type
#                          (SNV, insertion or deletion: the sign of len(ALT) - len(REF)), drawn with base R sample()
#                          after set.seed(--seed) for every gene and type (with replacement when there are too few,
#                          duplicates then dropped)
#             Credible sets qualify on all their variants, but only variants that can be featurized become positives
#             or negatives: autosomal, A/C/G/T alleles with REF != ALT, REF or ALT matching GRCh38, and a gene in the
#             gene table on the variant's chromosome. Writes the pairs (--out-pairs: split, gene_id, variant_id, pip,
#             label) and the input of sceems_featurize.R --step prepare (--out-variants: variant_id, gene_id).
#   assemble  the selected pairs with their features (sceems_featurize.R --step features) as the training tables that
#             sceems_train.R and sceems_weight_search.R read:
#             OUT_DIR/{train,train_restricted,test}/<cohort>/annotated_data_<cohort>_<chrom>.parquet, listed in
#             OUT_DIR/<cohort>.training_sets.tsv (split, chrom, pairs, positives, file)

.d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
source(file.path(.d, "sceems_common.R"))
suppressPackageStartupMessages(library(argparser))
# pecotmr reads the fine-mapping results; loaded here, at the top level, because loading it inside a function makes R
# print a harmless "stack imbalance" warning
stopifnot(suppressMessages(requireNamespace("pecotmr", quietly = TRUE)))

p <- arg_parser("scEEMS training and test sets from fine-mapping results (see --step)")
p <- add_argument(p, "--step", type = "character", help = "select or assemble")
p <- add_argument(p, "--finemapping-list", type = "character",
                  help = "[select] file listing the pecotmr QtlFineMappingResult .rds files, one per line (relative paths: from the list's folder)")
p <- add_argument(p, "--context", type = "character", default = "",
                  help = "[select] context (cell type) of the fits to use (required if the files hold several)")
p <- add_argument(p, "--method", type = "character", default = "",
                  help = "[select] fine-mapping method of the fits to use (required if the files hold several)")
p <- add_argument(p, "--fasta", type = "character", help = "[select] GRCh38 FASTA (indexed)")
p <- add_argument(p, "--genes", type = "character", help = "[select] gene table: gene_id, gene_name, chrom, gene_TSS")
p <- add_argument(p, "--npr", type = "numeric", default = 10, help = "[select] negatives per positive")
p <- add_argument(p, "--seed", type = "numeric", default = 42, help = "[select] seed of the negative draws")
p <- add_argument(p, "--train-cs-pip", type = "numeric", default = 0.1,
                  help = "[select] train: a credible set qualifies when its top variant's PIP exceeds this")
p <- add_argument(p, "--train-member-pip", type = "numeric", default = 0.05,
                  help = "[select] train: PIP above which a member of a qualifying credible set is a positive")
p <- add_argument(p, "--train-outside-pip", type = "numeric", default = 0.5,
                  help = "[select] train: PIP above which a variant outside any credible set is a positive")
p <- add_argument(p, "--restricted-pip", type = "numeric", default = 0.9,
                  help = "[select] train_restricted: PIP above which a credible-set member is a positive")
p <- add_argument(p, "--test-pip", type = "numeric", default = 0.9, help = "[select] test: smallest PIP of a positive")
p <- add_argument(p, "--negative-pip", type = "numeric", default = 0.01, help = "[select] negatives have PIP below this")
p <- add_argument(p, "--out-pairs", type = "character", help = "[select] output: the selected pairs (TSV)")
p <- add_argument(p, "--out-variants", type = "character",
                  help = "[select] output: variant_id, gene_id of the pairs, input of sceems_featurize.R --step prepare")
p <- add_argument(p, "--pairs", type = "character", help = "[assemble] --out-pairs of select")
p <- add_argument(p, "--features", type = "character", help = "[assemble] --out-dir of sceems_featurize.R --step features")
p <- add_argument(p, "--cohort", type = "character", help = "[assemble] cohort name used in the table file names")
p <- add_argument(p, "--out-dir", type = "character", help = "[assemble] output directory")
argv <- parse_args(p)

need <- function(...) for (a in c(...)) if (is.na(argv[[a]]) || !nzchar(argv[[a]]))
  stop("--", gsub("_", "-", a), " is required for --step ", argv$step)
SPLITS <- c("train", "train_restricted", "test")
variant_type <- function(ref, alt) sign(nchar(alt) - nchar(ref))     # -1 deletion, 0 SNV, 1 insertion

# ------------------------------------------------------------------ select
# PIP and 95% credible set (0: none) of every variant of each gene's fit
read_fits <- function(files, context, method) {
  out <- list()
  for (f in files) {
    x <- readRDS(f)
    keys <- as.data.frame(S4Vectors::mcols(x))[, c("study", "context", "trait", "method")]
    if (nzchar(context)) keys <- keys[keys$context == context, , drop = FALSE]
    if (nzchar(method)) keys <- keys[keys$method == method, , drop = FALSE]
    if (!nrow(keys)) next
    tl <- as.data.frame(S4Vectors::mcols(pecotmr::topLoci(x)))
    for (i in seq_len(nrow(keys))) {
      k <- keys[i, ]
      p <- pecotmr::pip(x, studyName = k$study, context = k$context, trait = k$trait, method = k$method)
      t <- tl[tl$study == k$study & tl$context == k$context & tl$trait == k$trait & tl$method == k$method, ]
      cs <- if ("cs_95" %in% names(t)) suppressWarnings(as.integer(sub(".*_", "", t$cs_95))) else integer()
      cs[is.na(cs)] <- 0L
      out[[length(out) + 1]] <- tibble(context = k$context, method = k$method, gene_id = sub("[.][0-9]+$", "", k$trait),
                                       variant_id = names(p), pip = unname(p),
                                       cs = coalesce(cs[match(names(p), t$variant_id)], 0L))
    }
  }
  fits <- bind_rows(out)
  if (!nrow(fits)) stop("no fits", if (nzchar(context)) paste0(" of context ", context), " in the fine-mapping files")
  several <- function(col) length(unique(fits[[col]])) > 1
  if (several("context")) stop("the fine-mapping files hold several contexts; choose one with --context")
  if (several("method")) stop("the fine-mapping files hold several methods; choose one with --method")
  dup <- fits |> distinct(gene_id, variant_id, .keep_all = TRUE) |> nrow()
  if (dup != nrow(fits)) stop("a gene is fine-mapped more than once in the fine-mapping files")
  fits
}

# Variants that can be featurized: autosomal, A/C/G/T alleles with REF != ALT, REF or ALT matching GRCh38
scorable_variants <- function(ids, fasta) {
  p <- strsplit(ids, ":", fixed = TRUE)
  part <- function(i) vapply(p, function(x) if (length(x) == 4) x[i] else NA_character_, "")
  chrom <- paste0("chr", sub("^chr", "", part(1)))
  pos <- suppressWarnings(as.integer(part(2)))
  ref <- toupper(part(3))
  alt <- toupper(part(4))
  ok <- chrom %in% CHROMS & !is.na(pos) & grepl("^[ACGT]+$", ref) & grepl("^[ACGT]+$", alt) & ref != alt
  fa <- Rsamtools::FaFile(fasta)
  sizes <- GenomeInfoDb::seqlengths(Rsamtools::seqinfo(fa))
  at <- function(n) {
    s <- rep(NA_character_, length(ids))
    i <- which(ok & pos + n - 1 <= sizes[chrom])
    if (length(i)) s[i] <- toupper(unname(as.character(Rsamtools::getSeq(fa, GenomicRanges::GRanges(chrom[i], IRanges::IRanges(pos[i], width = n[i]))))))
    s
  }
  r <- at(nchar(ref))
  a <- at(nchar(alt))
  tibble(variant_id = ids, chrom = chrom, scorable = ok & ((!is.na(r) & r == ref) | (!is.na(a) & a == alt)))
}

select_pairs <- function(argv) {
  need("finemapping_list", "fasta", "genes", "out_pairs", "out_variants")
  files <- trimws(readLines(argv$finemapping_list))
  files <- files[nzchar(files)]
  rel <- !grepl("^(/|~)", files)                        # relative paths are relative to the list's folder
  files[rel] <- file.path(dirname(argv$finemapping_list), files[rel])
  fits <- read_fits(files, argv$context, argv$method)
  genes <- vroom(argv$genes, delim = "\t", col_types = cols(gene_TSS = col_double(), .default = col_character()),
                 progress = FALSE)
  sv <- scorable_variants(unique(fits$variant_id), argv$fasta)
  fits <- fits |> left_join(sv, by = "variant_id") |>
    mutate(gene_ok = paste(gene_id, chrom) %in% paste(genes$gene_id, genes$chrom)[!is.na(genes$gene_TSS)],
           usable = scorable & gene_ok, type = variant_type(sub("^[^:]+:[^:]+:([^:]+):.*$", "\\1", variant_id),
                                                            sub("^.*:", "", variant_id)))

  # positives: credible sets qualify on all their variants, before keeping the usable ones
  top <- fits |> filter(cs > 0) |> group_by(gene_id, cs) |> summarise(top = max(pip), .groups = "drop")
  fits <- fits |> left_join(top, by = c("gene_id", "cs"))
  positive <- list(
    train = (fits$cs > 0 & !is.na(fits$top) & fits$top > argv$train_cs_pip & fits$pip > argv$train_member_pip) |
      (fits$cs == 0 & fits$pip > argv$train_outside_pip),
    train_restricted = fits$cs > 0 & fits$pip > argv$restricted_pip,
    test = fits$pip >= argv$test_pip)

  pairs <- list()
  report <- list()
  for (s in SPLITS) {
    pos <- fits[positive[[s]] & fits$usable, ]
    neg <- list()
    for (g in sort(unique(pos$gene_id))) {
      need_n <- table(factor(pos$type[pos$gene_id == g], levels = c(0, 1, -1))) * argv$npr
      pool <- fits[fits$gene_id == g & fits$usable & fits$pip < argv$negative_pip, ]
      drawn <- character()
      for (t in names(need_n)) {
        cand <- pool$variant_id[pool$type == as.integer(t)]
        n <- as.integer(need_n[[t]])
        if (!n || !length(cand)) next
        set.seed(argv$seed)
        drawn <- c(drawn, cand[sample.int(length(cand), n, replace = length(cand) < n)])
      }
      drawn <- unique(drawn)
      neg[[g]] <- pool[match(drawn, pool$variant_id), ]
    }
    neg <- bind_rows(neg)
    pairs[[s]] <- bind_rows(mutate(neg, label = 0L), mutate(pos, label = 1L)) |>
      transmute(split = s, gene_id, variant_id, chrom, pip, label)
    report[[s]] <- sprintf("%s: %d positives (%d not featurizable dropped) and %d negatives in %d genes", s, nrow(pos),
                           sum(positive[[s]] & !fits$usable), nrow(neg), n_distinct(pos$gene_id))
  }
  pairs <- bind_rows(pairs)
  vroom_write(pairs, argv$out_pairs, delim = "\t", progress = FALSE)
  vroom_write(distinct(pairs, variant_id, gene_id), argv$out_variants, delim = "\t", progress = FALSE)
  message(sprintf("%d genes, %d variants fit (%s); %d distinct variant-gene pairs selected", n_distinct(fits$gene_id),
                  nrow(fits), unique(fits$context), nrow(distinct(pairs, variant_id, gene_id))))
  for (r in report) message("  ", r)
}

# ------------------------------------------------------------------ assemble
assemble <- function(argv) {
  need("pairs", "features", "cohort", "out_dir")
  sel <- vroom(argv$pairs, delim = "\t", col_types = cols(pip = col_double(), label = col_integer(),
                                                          .default = col_character()), progress = FALSE)
  parts <- list.files(argv$features, "^features_[0-9]+[.]parquet$", full.names = TRUE)
  if (!length(parts)) stop("no features_<k>.parquet in ", argv$features)
  feat <- bind_rows(lapply(parts[natural_order(parts)], read_parquet))
  # the featurized variant_id is oriented to GRCh38 (sceems_featurize.R --step prepare): match either orientation
  id <- paste0("chr", sub("^chr", "", sel$variant_id))
  p <- strsplit(id, ":", fixed = TRUE)
  swapped <- vapply(p, function(x) paste(x[1], x[2], x[4], x[3], sep = ":"), "")
  key <- paste(feat$variant_id, feat$gene_id)
  row <- match(paste(id, sel$gene_id), key)
  row[is.na(row)] <- match(paste(swapped, sel$gene_id), key)[is.na(row)]
  manifest <- list()
  for (s in SPLITS) {
    k <- which(sel$split == s & !is.na(row))
    if (!length(k)) next
    tab <- bind_cols(feat[row[k], ], tibble(pip = sel$pip[k], label = sel$label[k]))
    dir <- file.path(argv$out_dir, s, argv$cohort)
    dir.create(dir, recursive = TRUE, showWarnings = FALSE)
    for (ch in intersect(CHROMS, unique(tab$CHR))) {
      f <- file.path(dir, sprintf("annotated_data_%s_%s.parquet", argv$cohort, ch))
      write_parquet(tab[tab$CHR == ch, ], f)
      manifest[[f]] <- tibble(split = s, chrom = ch, pairs = sum(tab$CHR == ch), positives = sum(tab$label[tab$CHR == ch] == 1),
                              file = file.path(s, argv$cohort, basename(f)))
    }
    message(sprintf("%s: %d pairs (%d positives); %d selected pairs without features left out", s, length(k),
                    sum(sel$label[k] == 1), sum(sel$split == s & is.na(row))))
  }
  if (!length(manifest)) stop("no selected pair has features in ", argv$features)
  vroom_write(bind_rows(manifest), file.path(argv$out_dir, paste0(argv$cohort, ".training_sets.tsv")), delim = "\t",
              progress = FALSE)
}

steps <- list(select = select_pairs, assemble = assemble)
if (is.na(argv$step) || !(argv$step %in% names(steps))) stop("--step must be one of ", paste(names(steps), collapse = ", "))
invisible(steps[[argv$step]](argv))
