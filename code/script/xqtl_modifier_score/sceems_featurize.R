#!/usr/bin/env Rscript
# sceems_featurize.R
#
# Features and scEEMS scores of variant-gene pairs (scEEMS 2.0 R port of featurization/ in github.com/daklab/scEEMS,
# commit 35f1cd3; the shared feature code is in sceems_common.R). Only running the two deep-learning models is left
# to Python: sceems_enformer.py and sceems_chrombpnet.py read the sequences written here and write the models'
# outputs, one chunk at a time, on a GPU when PyTorch finds one.
#
# Steps (--step), in order:
#   prepare    check the variants against GRCh38 (REF/ALT oriented to the genome) and pair each with its gene, or
#              with every gene whose TSS is within --window bp: --out-variants, --out-pairs
#   sequences  reference and alternate sequences, built as for the training data (kipoiseq's VariantSeqExtractor
#              as the Enformer usage notebook used it), in gzipped FASTA chunks in --out-dir:
#                enformer_<k>.fa.gz    the central 196,608 bp, the part Enformer uses, of the 393,216 bp window
#                                      centred on the variant; records <variant_id>|ref and <variant_id>|alt
#                chrombpnet_<k>.fa.gz  2,114 bp centred on each ChromBPNet peak whose centre is within 1,024 bp of
#                                      the variant; records <pair>|<cell type>|<assay>|ref and ...|alt, the pairs
#                                      being listed in chrombpnet_pairs.tsv
#              then sceems_enformer.py writes enformer_<k>.parquet and sceems_chrombpnet.py chrombpnet_<k>.tsv.
#              Sequences scored before keep their scores and are not written again: those of the earlier run in
#              --out-dir (which the new run replaces) and in the --scored folders, matched by the MD5 of their letters
#              (and for ChromBPNet the cell type and assay, whose models score them), go to enformer_0.parquet and
#              chrombpnet_0.tsv. enformer_sequences.tsv and chrombpnet_sequences.tsv give each sequence's MD5 and chunk
#   gpn_star   GPN-STAR LLR of each SNV: its training score if it is a training variant, else the published
#              genome-wide score with its mutation-rate calibration undone (--out, parquet)
#   gnomad     gnomAD v3.1 allele frequency, the gnomad_MAF feature (--out, TSV)
#   features   the feature table of the variant-gene pairs, as upstream steps 2-3 built the training data: one
#              parquet part per Enformer chunk in --out-dir, listed in --out-dir/features.tsv
#   score      predictions of the models of each cohort (--out, TSV: pred_<cell type>_<model>, the cell type being the
#              cohort without "_mega_eQTL"; --out-matrix, the feature matrix)

.d <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE)[1L]))
source(file.path(.d, "sceems_common.R"))
suppressPackageStartupMessages(library(argparser))

p <- arg_parser("scEEMS features and scores of variant-gene pairs (see --step)")
p <- add_argument(p, "--step", type = "character", help = "prepare, sequences, gpn_star, gnomad, features or score")
p <- add_argument(p, "--variants", type = "character",
                  help = "[prepare] input variant table; [sequences, gpn_star, gnomad, features] variants.tsv of prepare")
p <- add_argument(p, "--pairs", type = "character", help = "[features] pairs.tsv of prepare")
p <- add_argument(p, "--fasta", type = "character", help = "[prepare, sequences, gpn_star] GRCh38 FASTA (indexed)")
p <- add_argument(p, "--genes", type = "character", help = "[prepare, features] genes.tsv: gene_id, gene_name, chrom, gene_TSS")
p <- add_argument(p, "--window", type = "numeric", default = 1e6,
                  help = "[prepare] largest variant-TSS distance when pairing a variant without a gene_id")
p <- add_argument(p, "--out-variants", type = "character", help = "[prepare] output variants.tsv")
p <- add_argument(p, "--out-pairs", type = "character", help = "[prepare] output pairs.tsv")
p <- add_argument(p, "--peaks", type = "character", help = "[sequences] chrombpnet_peaks.tsv.gz of the data release")
p <- add_argument(p, "--enformer-chunk", type = "numeric", default = 500, help = "[sequences] variants per Enformer chunk")
p <- add_argument(p, "--scored", type = "character", default = "",
                  help = "[sequences] comma-separated earlier --out-dir folders whose model scores to reuse (besides --out-dir)")
p <- add_argument(p, "--chrombpnet-chunk", type = "numeric", default = 20000,
                  help = "[sequences] variant-peak pairs per ChromBPNet chunk")
p <- add_argument(p, "--sequences-dir", type = "character",
                  help = "[features] --out-dir of sequences, with the Enformer and ChromBPNet outputs")
p <- add_argument(p, "--training-scores", type = "character",
                  help = "[gpn_star] GPN-STAR scores of the training variants (gpn_star_scores_all.parquet)")
p <- add_argument(p, "--scores", type = "character",
                  help = "[gpn_star] genome-wide GPN-STAR LLR files with {chrom}, e.g. 'DIR/llr_{chrom}.parquet'")
p <- add_argument(p, "--calibration", type = "character", help = "[gpn_star] calibration_table/llr.parquet of the model")
p <- add_argument(p, "--vcf", type = "character",
                  help = "[gnomad] gnomAD v3.1 genomes VCFs (tabix-indexed) with {chrom}, e.g. 'DIR/gnomad.genomes.v3.1.sites.{chrom}.vcf.bgz'")
p <- add_argument(p, "--targets", type = "character", help = "[features] targets_human.txt (Enformer tracks)")
p <- add_argument(p, "--annotations", type = "character", help = "[features] celltype_annotations.bed.gz")
p <- add_argument(p, "--abc", type = "character", help = "[features] abc_scores.tsv.gz")
p <- add_argument(p, "--columns-dict", type = "character", help = "[features, score] columns_dict.json (sceems_release.py)")
p <- add_argument(p, "--features", type = "character", help = "[score] --out-dir of features")
p <- add_argument(p, "--gnomad-maf", type = "character",
                  help = "[score] --out of gnomad (or a directory of gnomad_MAF_<chrom>.tsv)")
p <- add_argument(p, "--gpn-star", type = "character", help = "[score] --out of gpn_star")
p <- add_argument(p, "--gene-lof", type = "character", help = "[score] GeneBayes gene constraint xlsx")
p <- add_argument(p, "--model-root", type = "character",
                  help = "[score] directory of one model directory per cohort (<model>_chr<N>.cbm, feature_cols.json)")
p <- add_argument(p, "--cohorts", type = "character", default = "",
                  help = "[score] comma-separated cohorts (default: every directory in --model-root)")
p <- add_argument(p, "--models", type = "character", default = "weighted_full",
                  help = "[score] comma-separated models: weighted_full, unweighted_full, weighted_restricted")
p <- add_argument(p, "--out", type = "character", help = "[gpn_star, gnomad, score] output file")
p <- add_argument(p, "--out-matrix", type = "character", default = "",
                  help = "[score] optional parquet of variant_id, gene_id and the model features")
p <- add_argument(p, "--out-dir", type = "character", help = "[sequences, features] output directory")
argv <- parse_args(p)

need <- function(...) for (a in c(...)) if (is.na(argv[[a]]) || !nzchar(argv[[a]]))
  stop("--", gsub("_", "-", a), " is required for --step ", argv$step)

CELLS <- c("microglia", "astrocyte", "oligodendrocyte", "neuron")
ASSAYS <- c("ATAC", "H3K27ac", "H3K4me3")
CBP_SCORES <- c("log_counts_diff_chrombpnet", "log_probs_diff_abs_sum_chrombpnet", "probs_jsd_diff_chrombpnet")
ENFORMER_WINDOW <- 393216
ENFORMER_INPUT <- 196608               # Enformer uses the central 196,608 bp of its 393,216 bp input
CENTRAL_BINS <- 32                     # diff_32: the 32 central of the 896 output bins
CBP_WINDOW <- 2114
PEAK_DISTANCE <- 1024                  # variant to peak centre
ABC_WINDOW <- 1024
# TFs of each cell type: for the cell-type products (upstream step 2) ...
TF_STEP2 <- list(
  microglia = c("ETS2", "FLI1", "SPI1", "IRF8", "PRDM1", "CEBPA", "CEBPB", "CEBPD", "CEBPE", "KLF11", "KLF2",
                "TFEC", "BACH1", "BATF", "BATF3", "RUNX1", "RUNX2", "RUNX3", "LYL1", "TAL1", "ELK3", "MEF2C",
                "CREB3L2", "ATF4", "MAFB", "SALL1", "eGFP-SALL1", "SMAD5", "MEF2A", "MEF2B", "SMAD2", "USF1",
                "STAT3", "eGFP-MAFG", "NFYB", "NRF1", "CREB1", "IRF1", "SOX9"),
  neuron = c("ASCL1", "ASCL5", "BHLHA15", "BHLHE22", "NEUROD1", "NEUROD2", "NEUROD6", "TWIST2", "EGR4", "SP8",
             "SP9", "MEIS3", "PKNOX2", "MSC", "KLF5", "KLF8", "TBR1", "HLF"),
  astrocyte = c("MEIS2", "NFIB", "TGIF1", "EMX2", "LHX2", "RFX2", "RFX4", "RORA", "RORB", "SOX1", "SOX2",
                "SOX21", "SOX9", "NFATC4", "SOX5", "POU3F2", "POU3F3", "POU3F4", "FOXG1", "FOXO1", "SP5"),
  oligodendrocyte = c("SOX10", "SOX13", "SOX21", "SOX3", "SOX6", "SOX8", "NHLH2", "NFIX", "SP7", "NFE2",
                      "E2F1", "CREB5", "POU3F3", "MYCN"))
# ... and for the TF scores (upstream step 3), which add further TFs
TF_STEP3 <- list(
  microglia = c(TF_STEP2$microglia, "SP1", "MAX", "ETS1", "HINFP", "ZNF416", "MEF2D", "NFIA"),
  neuron = c(TF_STEP2$neuron, "MEF2B", "SP1", "NRF1", "GATA3", "MEF2C", "EGR2", "GFI1B", "TEAD1"),
  astrocyte = c(TF_STEP2$astrocyte, "RFX1", "MYB", "NFIC", "FOXK2", "ATF3", "SP1", "ATF1", "ZNF416", "MEF2D"),
  oligodendrocyte = c(TF_STEP2$oligodendrocyte, "CTCF", "SP1", "RFX1", "FOSL2", "MYB", "E2F7", "ATF7",
                      "RUNX1", "USF1", "YY2", "GFI1B", "FOXJ2", "ETV1"))

read_tsv_chr <- function(path) vroom(path, delim = "\t", col_types = cols(.default = col_character()),
                                     na = character(), trim_ws = FALSE, progress = FALSE)
read_variants <- function(path)
  vroom(path, delim = "\t", col_types = cols(BP = col_integer(), .default = col_character()), progress = FALSE)
read_genes <- function(path)
  vroom(path, delim = "\t", col_types = cols(gene_TSS = col_double(), .default = col_character()), progress = FALSE)
chunk_files <- function(dir, prefix, ext) {
  f <- list.files(dir, sprintf("^%s_[0-9]+[.]%s$", prefix, gsub(".", "[.]", ext, fixed = TRUE)), full.names = TRUE)
  f[natural_order(f)]
}

# ------------------------------------------------------------------ genome
open_genome <- function(fasta) {
  fa <- Rsamtools::FaFile(fasta)
  open(fa)
  list(fa = fa, sizes = GenomeInfoDb::seqlengths(Rsamtools::seqinfo(fa)))
}

# Uppercase sequences at 1-based positions (vectorized); NA where the range runs past the chromosome end
seq_at <- function(g, chrom, pos, n) {
  out <- rep(NA_character_, length(chrom))
  inside <- chrom %in% names(g$sizes) & pos >= 1
  inside[inside] <- pos[inside] + n[inside] - 1 <= g$sizes[chrom[inside]]
  if (any(inside))
    out[inside] <- toupper(unname(as.character(Rsamtools::getSeq(
      g$fa, GenomicRanges::GRanges(chrom[inside], IRanges::IRanges(pos[inside], width = n[inside]))))))
  out
}

# Uppercase sequence of the 0-based half-open interval [start, end); positions outside the chromosome read as N
genome_fetch <- function(g, chrom, start, end) {
  size <- g$sizes[[chrom]]
  s <- max(start, 0)
  e <- min(end, size)
  seq <- if (e > s) unname(as.character(Rsamtools::getSeq(g$fa, GenomicRanges::GRanges(chrom, IRanges::IRanges(s + 1, e))))) else ""
  paste0(strrep("N", max(-start, 0)), toupper(seq), strrep("N", max(end - size, 0)))
}

# (start, end) of kipoiseq's Interval(chrom, start, end).resize(width) on the + strand
vs_window <- function(start, end, width) {
  if (end - start == width) return(c(start, end))
  center <- (start + end) %/% 2 + (start + end) %% 2
  c(center - width %/% 2 - width %% 2, center + width %/% 2)
}

# Reference and alternate sequence of the window [start, end) for the variant chrom:pos:ref:alt (pos 1-based): the
# steps of kipoiseq 0.7.1's VariantSeqExtractor.extract(interval, [variant], anchor, fixed_len = TRUE) with the anchor
# the Enformer usage notebook passes (the window centre relative to its start, which kipoiseq clamps into the
# window). For one variant the alternate is the reference with REF replaced by ALT; deletions extend and insertions
# truncate the window on the side away from the anchor, so its length is unchanged.
piece <- function(seq, start) list(seq = seq, start = start, end = start + nchar(seq))
slice_piece <- function(p, i, j = Inf) {                          # Python's seq[i:j] on a piece
  n <- nchar(p$seq)
  i <- min(max(i, 0), n)
  j <- max(min(max(j, 0), n), i)
  list(seq = substr(p$seq, i + 1, j), start = p$start + i, end = p$start + j)
}
vs_sequences <- function(g, chrom, start, end, pos, ref, alt) {
  reference <- genome_fetch(g, chrom, start, end)
  anchor <- (start + end) %/% 2 + (start + end) %% 2 - start
  anchor <- max(min(anchor, end), start)
  s <- pos - 1
  pairs <- list(list(r = piece(ref, s), a = piece(alt, s)))
  split <- list()                                                 # 1. split a variant spanning the anchor
  for (p in pairs) {
    if (p$r$start < anchor && anchor < p$r$end) {
      mid <- anchor - p$r$start
      split <- c(split, list(list(r = slice_piece(p$r, 0, mid), a = slice_piece(p$a, 0, mid)),
                             list(r = slice_piece(p$r, mid), a = slice_piece(p$a, mid))))
    } else split <- c(split, list(p))
  }
  starts <- vapply(split, function(p) p$r$start, 0)
  up <- split[starts >= anchor]
  up <- up[order(starts[starts >= anchor])]
  down <- split[starts < anchor]
  down <- down[order(-starts[starts < anchor])]
  istart <- start                                                 # 2. extend the window for deletions
  iend <- end
  for (p in up) if (nchar(p$a$seq) < nchar(p$r$seq)) iend <- iend + nchar(p$r$seq) - nchar(p$a$seq)
  for (p in down) if (nchar(p$a$seq) < nchar(p$r$seq)) istart <- istart - (nchar(p$r$seq) - nchar(p$a$seq))
  seq <- genome_fetch(g, chrom, istart, iend)
  ref_piece <- function(x, y) {
    i <- x - istart
    n <- max(0, y - x)
    if (n == 0) "" else substr(seq, i + 1, i + n)
  }
  down_parts <- character()                                       # 3. build outwards from the anchor
  prev <- anchor
  for (p in down) {
    if (p$r$end <= istart) break
    down_parts <- c(down_parts, ref_piece(p$r$end, prev), p$a$seq)
    prev <- p$r$start
  }
  down_parts <- c(down_parts, ref_piece(istart, prev))
  up_parts <- character()
  prev <- anchor
  for (p in up) {
    if (p$r$start >= iend) break
    up_parts <- c(up_parts, ref_piece(prev, p$r$start), p$a$seq)
    prev <- p$r$end
  }
  up_parts <- c(up_parts, ref_piece(prev, iend))
  down_str <- paste(rev(down_parts), collapse = "")
  up_str <- paste(up_parts, collapse = "")
  down_len <- anchor - start                                      # 4. cut to the window length
  up_len <- end - anchor
  n <- nchar(down_str)
  down_str <- if (down_len > 0) substr(down_str, max(1, n - down_len + 1), n) else ""
  up_str <- if (up_len > 0) substr(up_str, 1, up_len) else ""
  c(reference = reference, alternate = paste0(down_str, up_str))
}

# ------------------------------------------------------------------ prepare
# Input: a TSV with a header and one variant per row (GRCh38, 1-based), columns chrom, pos, ref, alt or a
# variant_id (chrom:pos:ref:alt), and optionally name (carried to the outputs as SNP) and gene_id (pair the variant
# with that gene; a variant without one is paired with every gene whose TSS is within --window bp). Only
# autosomes, alleles of A/C/G/T with REF != ALT; a variant whose ALT, not REF, matches GRCh38 has the two swapped,
# and one matching neither is dropped (the sequence features compare the genome with the sequence carrying ALT).
prepare <- function(argv) {
  need("variants", "fasta", "genes", "out_variants", "out_pairs")
  raw <- read_tsv_chr(argv$variants)
  col <- setNames(names(raw), tolower(trimws(names(raw))))
  if ("variant_id" %in% names(col)) {
    parts <- strsplit(raw[[col[["variant_id"]]]], ":", fixed = TRUE)
    if (max(lengths(parts), 0) != 4) stop("variant_id must be chrom:pos:ref:alt")
    part <- function(i) vapply(parts, function(x) if (length(x) >= i) x[i] else NA_character_, "")
    v <- tibble(chrom = part(1), pos = part(2), ref = part(3), alt = part(4))
  } else if (all(c("chrom", "pos", "ref", "alt") %in% names(col))) {
    v <- tibble(chrom = raw[[col[["chrom"]]]], pos = raw[[col[["pos"]]]], ref = raw[[col[["ref"]]]],
                alt = raw[[col[["alt"]]]])
  } else stop("the variant table needs columns chrom, pos, ref, alt (or variant_id)")
  v <- mutate(v, across(everything(), trimws))
  v$input_variant <- paste(v$chrom, v$pos, v$ref, v$alt, sep = ":")
  v$name <- if ("name" %in% names(col)) trimws(raw[[col[["name"]]]]) else ""
  v$gene_id <- if ("gene_id" %in% names(col)) sub("[.][0-9]+$", "", trimws(raw[[col[["gene_id"]]]])) else ""
  v$chrom <- paste0("chr", sub("^chr", "", v$chrom))
  v$ref <- toupper(v$ref)
  v$alt <- toupper(v$alt)
  n_in <- nrow(v)

  problems <- c()
  ok <- v$chrom %in% CHROMS
  problems["not on an autosome"] <- sum(!ok)
  valid <- !is.na(v$pos) & grepl("^[0-9]+$", v$pos) & grepl("^[ACGT]+$", v$ref) & grepl("^[ACGT]+$", v$alt) &
    v$ref != v$alt
  problems["position or alleles not valid (alleles must be A/C/G/T, REF != ALT)"] <- sum(ok & !valid)
  v <- v[ok & valid, ]
  v$pos <- as.integer(v$pos)

  g <- open_genome(argv$fasta)
  at_ref <- seq_at(g, v$chrom, v$pos, nchar(v$ref))
  at_alt <- seq_at(g, v$chrom, v$pos, nchar(v$alt))
  is_ref <- !is.na(at_ref) & at_ref == v$ref
  is_alt <- !is_ref & !is.na(at_alt) & at_alt == v$alt
  problems["neither allele matches GRCh38"] <- sum(!is_ref & !is_alt)
  swap <- is_alt
  r <- v$ref
  v$ref[swap] <- v$alt[swap]
  v$alt[swap] <- r[swap]
  v <- v[is_ref | is_alt, ]
  n_swap <- sum(swap)

  v$variant_id <- paste(v$chrom, v$pos, v$ref, v$alt, sep = ":")
  v$SNP <- ifelse(v$name != "", v$name, v$variant_id)
  variants <- v[!duplicated(v$variant_id), ] |>
    transmute(variant_id, CHR = chrom, BP = pos, REF = ref, ALT = alt, SNP, input_variant)
  vroom_write(variants, argv$out_variants, delim = "\t", progress = FALSE)

  # variant-gene pairs: the given genes, else the genes with a TSS within --window bp
  genes <- read_genes(argv$genes)
  given <- distinct(v[v$gene_id != "", c("variant_id", "chrom", "gene_id")]) |>
    left_join(genes, by = "gene_id", suffix = c("", "_gene"), relationship = "many-to-many")
  unknown <- is.na(given$gene_TSS)
  other_chrom <- !is.na(given$chrom_gene) & given$chrom_gene != given$chrom
  problems["gene_id not in the gene table (pair dropped)"] <- sum(unknown)
  problems["gene_id on another chromosome (pair dropped)"] <- sum(other_chrom)
  pairs_given <- given[!unknown & !other_chrom, c("variant_id", "gene_id", "gene_name")]
  rest <- variants[!(variants$variant_id %in% given$variant_id), ]
  gw <- genes[!is.na(genes$chrom) & !is.na(genes$gene_TSS), ]
  hits <- GenomicRanges::findOverlaps(
    GenomicRanges::GRanges(rest$CHR, IRanges::IRanges(pmax(rest$BP - argv$window, 1), rest$BP + argv$window)),
    GenomicRanges::GRanges(gw$chrom, IRanges::IRanges(gw$gene_TSS, width = 1)))
  win <- tibble(q = S4Vectors::queryHits(hits), s = S4Vectors::subjectHits(hits)) |>
    arrange(q, gw$gene_TSS[s], s)
  pairs <- bind_rows(pairs_given, tibble(variant_id = rest$variant_id[win$q], gene_id = gw$gene_id[win$s],
                                         gene_name = gw$gene_name[win$s])) |> distinct()
  vroom_write(pairs, argv$out_pairs, delim = "\t", progress = FALSE)

  message(sprintf("%d input rows -> %d variants (%d with REF/ALT swapped to GRCh38), %d variant-gene pairs, %d genes",
                  n_in, nrow(variants), n_swap, nrow(pairs), n_distinct(pairs$gene_id)))
  for (k in names(problems)) if (problems[[k]] > 0) message(sprintf("  dropped: %d %s", problems[[k]], k))
}

# ------------------------------------------------------------------ sequences
write_fasta_gz <- function(names, seqs, path) {
  con <- gzfile(path, "w", compression = 1)
  on.exit(close(con))
  writeLines(paste0(">", names, "\n", seqs), con)
}

# Model scores of earlier runs, for reuse: each sequence (Enformer) and each reference/alternate pair of sequences
# of a cell type and assay (ChromBPNet) that an earlier run of this step wrote, identified by the MD5 of its letters,
# whose model output exists
scored_enformer <- function(dirs) {
  bind_rows(tibble(sequence = character(), md5 = character(), file = character()), lapply(dirs, function(d) {
    f <- file.path(d, "enformer_sequences.tsv")
    if (!file.exists(f)) return(NULL)
    x <- vroom(f, delim = "\t", col_types = cols(chunk = col_integer(), .default = col_character()), progress = FALSE)
    x$file <- file.path(d, sprintf("enformer_%d.parquet", x$chunk))
    x[file.exists(x$file), c("sequence", "md5", "file")]
  })) |> distinct(sequence, md5, .keep_all = TRUE)
}

scored_chrombpnet <- function(dirs) {
  empty <- tibble(key = character(), !!!setNames(rep(list(numeric()), length(CBP_SCORES)), CBP_SCORES))
  bind_rows(empty, lapply(dirs, function(d) {
    f <- file.path(d, "chrombpnet_sequences.tsv")
    out <- chunk_files(d, "chrombpnet", "tsv")
    if (!file.exists(f) || !length(out)) return(NULL)
    x <- vroom(f, delim = "\t", col_types = cols(pair = col_integer(), chunk = col_integer(), .default = col_character()),
               progress = FALSE)
    s <- bind_rows(lapply(out, vroom, delim = "\t", col_types = cols(pair = col_integer(), .default = col_double()),
                          progress = FALSE))
    inner_join(x, s, by = "pair") |> transmute(key = paste(cell_type, assay, ref_md5, alt_md5), across(all_of(CBP_SCORES)))
  })) |> distinct(key, .keep_all = TRUE)
}

sequences <- function(argv) {
  need("variants", "fasta", "peaks", "out_dir")
  v <- read_variants(argv$variants)
  g <- open_genome(argv$fasta)
  out <- sub("/+$", "", argv$out_dir)
  scored <- if (is.na(argv$scored) || !nzchar(argv$scored)) character() else strsplit(argv$scored, ",", fixed = TRUE)[[1]]
  sources <- unique(c(if (dir.exists(out)) out, scored))
  old_enf <- scored_enformer(sources)
  old_cbp <- scored_chrombpnet(sources)
  # the run is written next to --out-dir and replaces it at the end: a failed run leaves the earlier one
  tmp <- paste0(out, ".new", Sys.getpid())
  unlink(tmp, recursive = TRUE)
  dir.create(tmp, recursive = TRUE)
  on.exit(unlink(tmp, recursive = TRUE), add = TRUE)
  md5 <- function(x) as.character(openssl::md5(x))

  # Enformer: the 393,216 bp window centred on the variant, of which Enformer uses the central 196,608 bp. A variant
  # whose two sequences were both scored before keeps those scores (enformer_0.parquet); the others are written in
  # chunks of --enformer-chunk variants
  crop <- (ENFORMER_WINDOW - ENFORMER_INPUT) / 2
  size <- 2 * argv$enformer_chunk
  todo <- tibble(sequence = character(), md5 = character(), seq = character())
  enf_index <- list(tibble(sequence = character(), md5 = character(), chunk = integer()))
  enf_reused <- list(tibble(sequence = character(), md5 = character(), file = character()))
  k <- 0L
  blocks <- split(seq_len(nrow(v)), ceiling(seq_len(nrow(v)) / argv$enformer_chunk))
  for (b in seq_along(blocks)) {
    i <- blocks[[b]]
    sq <- vapply(i, function(j) {
      w <- vs_window(v$BP[j] - 1, v$BP[j] - 1, ENFORMER_WINDOW)
      substr(vs_sequences(g, v$CHR[j], w[1], w[2], v$BP[j], v$REF[j], v$ALT[j]), crop + 1, crop + ENFORMER_INPUT)
    }, c(reference = "", alternate = ""))
    x <- tibble(sequence = paste0(rep(v$variant_id[i], each = 2), c("|ref", "|alt")), md5 = md5(as.vector(sq)),
                seq = as.vector(sq))
    hit <- match(paste(x$sequence, x$md5), paste(old_enf$sequence, old_enf$md5))
    done <- rep(!is.na(hit[c(TRUE, FALSE)]) & !is.na(hit[c(FALSE, TRUE)]), each = 2)
    enf_reused[[b + 1]] <- tibble(sequence = x$sequence[done], md5 = x$md5[done], file = old_enf$file[hit[done]])
    todo <- bind_rows(todo, x[!done, ])
    while (nrow(todo) >= size || (b == length(blocks) && nrow(todo) > 0)) {
      n <- seq_len(min(nrow(todo), size))
      k <- k + 1L
      write_fasta_gz(todo$sequence[n], todo$seq[n], file.path(tmp, sprintf("enformer_%d.fa.gz", k)))
      enf_index[[length(enf_index) + 1]] <- tibble(sequence = todo$sequence[n], md5 = todo$md5[n], chunk = k)
      todo <- todo[-n, ]
    }
  }
  enf_reused <- bind_rows(enf_reused)
  if (nrow(enf_reused)) {
    parts <- lapply(unique(enf_reused$file), function(f) {
      t <- read_parquet(f, as_data_frame = FALSE)
      t[which(as.vector(t$sequence) %in% enf_reused$sequence[enf_reused$file == f]), ]
    })
    write_parquet(do.call(concat_tables, parts), file.path(tmp, "enformer_0.parquet"))
    enf_index[[length(enf_index) + 1]] <- transmute(enf_reused, sequence, md5, chunk = 0L)
  }
  vroom_write(bind_rows(enf_index), file.path(tmp, "enformer_sequences.tsv"), delim = "\t", progress = FALSE)

  # ChromBPNet: every peak of each cell type and assay whose centre is within 1,024 bp of the variant. A pair whose
  # two sequences were scored before by the models of its cell type and assay keeps those scores (chrombpnet_0.tsv);
  # the others are written in chunks of --chrombpnet-chunk pairs
  peaks <- vroom(argv$peaks, delim = "\t", col_types = cols(start = col_double(), end = col_double(),
                                                             .default = col_character()), progress = FALSE)
  peaks$peak_center <- peaks$start + (peaks$end - peaks$start) %/% 2
  hits <- GenomicRanges::findOverlaps(
    GenomicRanges::GRanges(v$CHR, IRanges::IRanges(v$BP - PEAK_DISTANCE, v$BP + PEAK_DISTANCE)),
    GenomicRanges::GRanges(peaks$chrom, IRanges::IRanges(peaks$peak_center, width = 1)))
  q <- S4Vectors::queryHits(hits)
  s <- S4Vectors::subjectHits(hits)
  pairs <- tibble(cell_type = peaks$cell_type[s], assay = peaks$assay[s], variant_id = v$variant_id[q],
                  CHR = v$CHR[q], BP = v$BP[q], REF = v$REF[q], ALT = v$ALT[q], peak_start = peaks$start[s],
                  peak_end = peaks$end[s], peak_center = peaks$peak_center[s]) |>
    mutate(distance = BP - peak_center) |>
    arrange(match(cell_type, CELLS), match(assay, ASSAYS), match(variant_id, v$variant_id), peak_center) |>
    mutate(pair = row_number(), .before = 1)
  vroom_write(pairs, file.path(tmp, "chrombpnet_pairs.tsv"), delim = "\t", progress = FALSE)
  size <- argv$chrombpnet_chunk
  todo <- tibble(pair = integer(), cell_type = character(), assay = character(), ref_md5 = character(),
                 alt_md5 = character(), ref = character(), alt = character())
  cbp_index <- list(tibble(pair = integer(), cell_type = character(), assay = character(), ref_md5 = character(),
                           alt_md5 = character(), chunk = integer()))
  cbp_reused <- list(old_cbp[0, c("key", CBP_SCORES)] |> transmute(pair = integer(), across(all_of(CBP_SCORES))))
  kc <- 0L
  blocks <- split(seq_len(nrow(pairs)), ceiling(seq_len(nrow(pairs)) / size))
  for (b in seq_along(blocks)) {
    i <- blocks[[b]]
    sq <- vapply(i, function(j) {
      w <- vs_window(pairs$peak_center[j] - 1, pairs$peak_center[j], CBP_WINDOW)
      vs_sequences(g, pairs$CHR[j], w[1], w[2], pairs$BP[j], pairs$REF[j], pairs$ALT[j])
    }, c(reference = "", alternate = ""))
    x <- tibble(pair = pairs$pair[i], cell_type = pairs$cell_type[i], assay = pairs$assay[i], ref_md5 = md5(sq[1, ]),
                alt_md5 = md5(sq[2, ]), ref = sq[1, ], alt = sq[2, ])
    hit <- match(paste(x$cell_type, x$assay, x$ref_md5, x$alt_md5), old_cbp$key)
    done <- !is.na(hit)
    cbp_reused[[b + 1]] <- bind_cols(tibble(pair = x$pair[done]), old_cbp[hit[done], CBP_SCORES])
    cbp_index[[length(cbp_index) + 1]] <- mutate(x[done, names(cbp_index[[1]])[1:5]], chunk = 0L)
    todo <- bind_rows(todo, x[!done, ])
    while (nrow(todo) >= size || (b == length(blocks) && nrow(todo) > 0)) {
      n <- seq_len(min(nrow(todo), size))
      kc <- kc + 1L
      nm <- paste(rep(todo$pair[n], each = 2), rep(todo$cell_type[n], each = 2), rep(todo$assay[n], each = 2),
                  c("ref", "alt"), sep = "|")
      write_fasta_gz(nm, as.vector(rbind(todo$ref[n], todo$alt[n])), file.path(tmp, sprintf("chrombpnet_%d.fa.gz", kc)))
      cbp_index[[length(cbp_index) + 1]] <- mutate(todo[n, names(cbp_index[[1]])[1:5]], chunk = kc)
      todo <- todo[-n, ]
    }
  }
  cbp_reused <- bind_rows(cbp_reused)
  if (nrow(cbp_reused)) vroom_write(arrange(cbp_reused, pair), file.path(tmp, "chrombpnet_0.tsv"), delim = "\t",
                                    progress = FALSE)
  vroom_write(arrange(bind_rows(cbp_index), pair), file.path(tmp, "chrombpnet_sequences.tsv"), delim = "\t",
              progress = FALSE)

  if (dir.exists(out)) {
    old <- paste0(out, ".old", Sys.getpid())
    if (!file.rename(out, old)) stop("cannot move the earlier ", out, " aside")
    on.exit(unlink(old, recursive = TRUE), add = TRUE)
    if (!file.rename(tmp, out)) {
      file.rename(old, out)
      stop("cannot move the sequences to ", out)
    }
  } else if (!file.rename(tmp, out)) stop("cannot move the sequences to ", out)
  message(sprintf("Enformer: %d variants, %d with earlier scores, %d to score in %d chunks", nrow(v),
                  nrow(enf_reused) / 2, nrow(v) - nrow(enf_reused) / 2, k))
  message(sprintf("ChromBPNet: %d variant-peak pairs, %d with earlier scores, %d to score in %d chunks", nrow(pairs),
                  nrow(cbp_reused), nrow(pairs) - nrow(cbp_reused), kc))
}

# ------------------------------------------------------------------ gpn_star
# The models use |gpn_star_llr|, the LLR of ALT versus REF under GPN-STAR gpn-star-hg38-p243-200m, which scored the
# training variants (training score; the negated score when the training ID has REF and ALT swapped). Other SNVs
# get the model's published genome-wide score, which is calibrated for mutation rate; the calibration is undone:
#   gpn_star_llr = llr_calibrated + llr_neutral_mean[5-bp reference context centred on the SNV "_" ALT]
# Insertions, deletions, multi-base substitutions and SNVs without a published score get none (missing). The
# genome-wide scores, the calibration and the genome are read only when an SNV is not a training variant.
gpn_star <- function(argv) {
  need("variants", "training_scores", "out")
  v <- read_variants(argv$variants)
  training <- read_gpn_star(argv$training_scores)
  out <- tibble(variant_id = v$variant_id, gpn_star_llr = NA_real_, source = "none")
  snv <- nchar(v$REF) == 1 & nchar(v$ALT) == 1
  llr <- training[[GPN_COL]][match(v$variant_id, training$variant_id)]
  swapped <- -training[[GPN_COL]][match(paste(v$CHR, v$BP, v$ALT, v$REF, sep = ":"), training$variant_id)]
  llr[is.na(llr)] <- swapped[is.na(llr)]
  llr[!snv] <- NA
  out$gpn_star_llr <- llr
  out$source[!is.na(llr)] <- "training"
  if (any(snv & is.na(llr))) {
    need("scores", "calibration", "fasta")
    if (!grepl("{chrom}", argv$scores, fixed = TRUE)) stop("--scores needs {chrom}, e.g. 'DIR/llr_{chrom}.parquet'")
    cal <- read_parquet(argv$calibration, col_select = c("pentanuc_mut", "llr_neutral_mean"))
    neutral <- setNames(cal$llr_neutral_mean, cal$pentanuc_mut)
    g <- open_genome(argv$fasta)
  }
  for (chrom in unique(v$CHR[snv & is.na(llr)])) {
    i <- which(v$CHR == chrom & snv & is.na(llr))
    pos <- sort(unique(v$BP[i]))
    s <- open_dataset(sub("{chrom}", chrom, argv$scores, fixed = TRUE)) |>
      filter(pos %in% !!pos) |> select(pos, ref, alt, llr_calibrated) |> collect() |>
      distinct(pos, ref, alt, .keep_all = TRUE)
    cal_llr <- s$llr_calibrated[match(paste(v$BP[i], v$REF[i], v$ALT[i]), paste(s$pos, s$ref, s$alt))]
    context <- paste0(seq_at(g, rep(chrom, length(i)), v$BP[i] - 2, rep(5, length(i))), "_", v$ALT[i])
    x <- as.numeric(cal_llr) + unname(neutral[context])
    out$gpn_star_llr[i] <- x
    out$source[i[!is.na(x)]] <- "gpn-star-scores"
  }
  write_parquet(out, argv$out)
  message("GPN-STAR: ", paste(sprintf("%d %s", as.vector(table(out$source)), names(table(out$source))), collapse = ", "))
}

# ------------------------------------------------------------------ gnomad
# INFO/AF of the gnomAD v3.1 genomes record at the same position with the same two alleles, in either orientation
# (the record's ALT frequency, as in training: not a minor-allele frequency); a record without AF counts as 0.
# Variants not in gnomAD get no value; scoring sets them to the median of the scored pairs, as training did.
record_af <- function(lines, bp, ref, alt) {
  same <- NA_real_
  swapped <- NA_real_
  for (l in lines) {
    f <- strsplit(l, "\t", fixed = TRUE)[[1]]
    if (as.integer(f[2]) != bp || f[5] == ".") next
    a1 <- strsplit(f[5], ",", fixed = TRUE)[[1]][1]
    kv <- strsplit(f[8], ";", fixed = TRUE)[[1]]
    value <- sub("^AF=", "", kv[startsWith(kv, "AF=")][1])
    af <- if (is.na(value) || value == ".") 0 else as.numeric(strsplit(value, ",", fixed = TRUE)[[1]][1])
    if (is.na(same) && f[4] == ref && a1 == alt) same <- af
    else if (is.na(swapped) && f[4] == alt && a1 == ref) swapped <- af
  }
  if (!is.na(same)) same else swapped
}

gnomad <- function(argv) {
  need("variants", "vcf", "out")
  if (!grepl("{chrom}", argv$vcf, fixed = TRUE)) stop("--vcf needs {chrom}, e.g. 'DIR/gnomad.genomes.v3.1.sites.{chrom}.vcf.bgz'")
  v <- read_variants(argv$variants)
  out <- list()
  for (chrom in unique(v$CHR)) {
    vc <- v[v$CHR == chrom, ]
    lines <- Rsamtools::scanTabix(Rsamtools::TabixFile(sub("{chrom}", chrom, argv$vcf, fixed = TRUE)),
                                  param = GenomicRanges::GRanges(chrom, IRanges::IRanges(vc$BP, vc$BP)))
    af <- vapply(seq_len(nrow(vc)), function(j) record_af(lines[[j]], vc$BP[j], vc$REF[j], vc$ALT[j]), 0)
    out[[chrom]] <- tibble(variant_id = vc$variant_id, gnomad_MAF = af)[!is.na(af), ]
  }
  out <- if (length(out)) bind_rows(out) else tibble(variant_id = character(), gnomad_MAF = numeric())
  vroom_write(out, argv$out, delim = "\t", progress = FALSE)
  message(sprintf("gnomAD: %d of %d variants found", nrow(out), nrow(v)))
}

# ------------------------------------------------------------------ features
features <- function(argv) {
  need("variants", "pairs", "sequences_dir", "targets", "annotations", "abc", "genes", "columns_dict", "out_dir")
  cd <- read_columns_dict(argv$columns_dict)
  targets <- vroom(argv$targets, delim = "\t", col_types = cols(index = col_integer(), .default = col_character()),
                   progress = FALSE)
  track_cols <- paste0("diff_32_", targets$identifier)
  keep_tracks <- !grepl("CAGE", targets$description, fixed = TRUE)
  chip <- targets[grepl("mean", targets$sum_stat, fixed = TRUE) & grepl("CHIP:", targets$description, fixed = TRUE), ]
  chip$TF <- vapply(strsplit(chip$description, ":", fixed = TRUE), `[`, "", 2)
  tf_columns <- function(tfs) paste0("diff_32_", chip$identifier[chip$TF %in% tfs])

  variants <- read_variants(argv$variants)
  genes <- read_genes(argv$genes)
  pairs <- vroom(argv$pairs, delim = "\t", col_types = cols(.default = col_character()), progress = FALSE) |>
    left_join(select(genes, gene_id, gene_TSS), by = "gene_id", relationship = "many-to-one")
  ann <- vroom(argv$annotations, delim = "\t", col_types = cols(start = col_double(), end = col_double(),
                                                                 .default = col_character()), progress = FALSE)
  abc <- vroom(argv$abc, delim = "\t", col_types = cols(start = col_double(), end = col_double(),
                                                         abc_score = col_double(), .default = col_character()),
               progress = FALSE) |> filter(gene_id %in% unique(pairs$gene_id))
  cbp_pairs <- vroom(file.path(argv$sequences_dir, "chrombpnet_pairs.tsv"), delim = "\t",
                     col_types = cols(pair = col_integer(), .default = col_character()), progress = FALSE)
  # the model outputs: one per sequence chunk, and chunk 0, the scores sequences reused from earlier runs
  outputs <- function(model, ext) {
    fa <- chunk_files(argv$sequences_dir, model, "fa.gz")
    none <- !file.exists(sub("[.]fa[.]gz$", paste0(".", ext), fa))
    if (any(none)) stop("no ", model, " output for ", paste(basename(fa[none]), collapse = ", "))
    chunk_files(argv$sequences_dir, model, ext)
  }
  cbp_out <- outputs("chrombpnet", "tsv")
  cbp <- bind_rows(tibble(pair = integer(), !!!setNames(rep(list(numeric()), length(CBP_SCORES)), CBP_SCORES)),
                   lapply(cbp_out, vroom, delim = "\t", col_types = cols(pair = col_integer(), .default = col_double()),
                          progress = FALSE)) |>
    inner_join(select(cbp_pairs, pair, cell_type, assay, variant_id), by = "pair")
  enf_out <- outputs("enformer", "parquet")
  dir.create(argv$out_dir, recursive = TRUE, showWarnings = FALSE)
  unlink(list.files(argv$out_dir, "^features_[0-9]+[.]parquet$", full.names = TRUE))    # parts of an earlier run

  n_pairs <- integer()
  parts <- sub("^enformer_", "features_", basename(enf_out))       # one part per chunk, numbered as the chunk
  for (k in seq_along(enf_out)) {
    # Enformer: diff_32 = sum over the central 32 bins of the reference prediction minus that of the alternate
    e <- read_parquet(enf_out[k])
    nm <- strsplit(e$sequence, "|", fixed = TRUE)
    id <- vapply(nm, `[`, "", 1)
    allele <- vapply(nm, `[`, "", 2)
    M <- as.matrix(e[, as.character(targets$index)])
    ids <- unique(id)
    ref_rows <- which(allele == "ref")
    alt_rows <- which(allele == "alt")
    D <- M[ref_rows[match(ids, id[ref_rows])], , drop = FALSE] - M[alt_rows[match(ids, id[alt_rows])], , drop = FALSE]
    colnames(D) <- track_cols
    df <- bind_cols(variants[match(ids, variants$variant_id), ], as_tibble(D[, keep_tracks, drop = FALSE]))
    new <- list()

    # cell-type annotations: the variant position inside an interval (BED [start, end)); every annotation of the
    # celltype group is a column, 0 when it has no interval in --annotations
    pos <- GenomicRanges::GRanges(df$CHR, IRanges::IRanges(df$BP, width = 1))
    products <- paste0(CELLS, "-enhancer_promoter_union_atac_500-", CELLS)      # computed below
    for (a in union(setdiff(cd$celltype, products), unique(ann$annotation))) {
      x <- ann[ann$annotation == a, ]
      new[[a]] <- as.integer(IRanges::overlapsAny(pos, GenomicRanges::GRanges(x$chrom, IRanges::IRanges(x$start + 1, x$end))))
    }
    for (b in cd$baseline) new[[b]] <- integer(nrow(df))            # 0 throughout the training data
    # TF features from the Enformer ChIP-seq tracks of each cell type's TFs
    rows <- function(cols, f) apply(D[, cols, drop = FALSE], 1, f)
    for (cell in CELLS) {
      nn <- as.integer(trunc(rows(tf_columns(TF_STEP2[[cell]]), max)))     # pandas .astype(int) truncates
      new[[paste0("none-none-", cell)]] <- nn
      new[[paste0(cell, "-enhancer_promoter_union_atac_500-", cell)]] <- new[[paste0(cell, "_enhancer_promoter_union_atac_500")]] * nn
      cols <- tf_columns(TF_STEP3[[cell]])
      new[[paste0("max_", cell, "_TF_score")]] <- rows(cols, max)
      new[[paste0("min_", cell, "_TF_score")]] <- rows(cols, min)
      new[[paste0("abs_max_", cell, "_TF_score")]] <- rows(cols, function(x) max(abs(x)))
    }

    # ChromBPNet: per cell type, score and assay, largest (>= 0), smallest (<= 0) and largest absolute value over
    # the variant's peaks; 0 for a variant near no peak
    for (cell in CELLS) for (score in CBP_SCORES) for (assay in ASSAYS) {
      s <- cbp[cbp$cell_type == cell & cbp$assay == assay & !is.na(cbp[[score]]) & cbp$variant_id %in% ids, ]
      agg <- if (nrow(s)) s |> group_by(variant_id) |>
        summarise(mx = max(.data[[score]]), mn = min(.data[[score]]), ab = max(abs(.data[[score]])), .groups = "drop") else
        tibble(variant_id = character(), mx = numeric(), mn = numeric(), ab = numeric())
      j <- match(df$variant_id, agg$variant_id)
      base <- paste0(cell, "-", score)
      new[[paste0(base, "_max_", assay)]] <- ifelse(is.na(j), 0, pmax(agg$mx[j], 0))
      new[[paste0(base, "_min_", assay)]] <- ifelse(is.na(j), 0, pmin(agg$mn[j], 0))
      new[[paste0(base, "_abs_max_", assay)]] <- ifelse(is.na(j), 0, agg$ab[j])
    }
    df <- bind_cols(df, as_tibble(new))

    # variant-gene pairs: distance to the TSS and ABC
    pk <- pairs[pairs$variant_id %in% ids, ]
    df <- inner_join(pk, df, by = "variant_id", relationship = "many-to-one")
    df$distance_TSS <- df$gene_TSS - df$BP
    df$abs_distance_TSS <- abs(df$distance_TSS)
    df$abs_distance_TSS_log <- log(df$abs_distance_TSS)
    q <- GenomicRanges::GRanges(paste(df$gene_id, df$CHR), IRanges::IRanges(df$BP - ABC_WINDOW, df$BP + ABC_WINDOW))
    for (cell in CELLS) {
      a <- abc[abc$cell_type == cell, ]
      hits <- GenomicRanges::findOverlaps(q, GenomicRanges::GRanges(paste(a$gene_id, a$chrom), IRanges::IRanges(a$start, a$end)))
      best <- numeric(nrow(df))
      if (length(hits)) {
        m <- tibble(q = S4Vectors::queryHits(hits), s = a$abc_score[S4Vectors::subjectHits(hits)]) |>
          group_by(q) |> summarise(s = max(s), .groups = "drop")
        best[m$q] <- m$s
      }
      df[[paste0("ABC_score_", cell)]] <- best
    }
    df$gene_TSS <- NULL
    write_parquet(df, file.path(argv$out_dir, parts[k]))
    n_pairs[k] <- nrow(df)
  }
  vroom_write(tibble(part = parts, pairs = n_pairs),
              file.path(argv$out_dir, "features.tsv"), delim = "\t", progress = FALSE)
  missing <- setdiff(variants$variant_id, unlist(lapply(enf_out, function(f) {
    sub("[|].*", "", read_parquet(f, col_select = "sequence")$sequence)
  })))
  if (length(missing)) message(sprintf("warning: %d variants have no Enformer scores and are left out", length(missing)))
  message(sprintf("features: %d variant-gene pairs in %d parts", sum(n_pairs), length(enf_out)))
}

# ------------------------------------------------------------------ score
# Each pair is scored, for each cohort, by the model that was trained without the variant's chromosome, as the
# released predictions were. gene_lof and gnomad_MAF missing for a pair are set to their median over all pairs.
score <- function(argv) {
  need("features", "gnomad_maf", "gpn_star", "gene_lof", "columns_dict", "model_root", "out")
  cd <- read_columns_dict(argv$columns_dict)
  glof <- read_gene_lof(argv$gene_lof)
  maf <- read_gnomad_maf(argv$gnomad_maf)
  gpn <- read_gpn_star(argv$gpn_star)
  cohorts <- if (nzchar(argv$cohorts)) strsplit(argv$cohorts, ",", fixed = TRUE)[[1]] else
    list.dirs(argv$model_root, full.names = FALSE, recursive = FALSE)
  models <- strsplit(argv$models, ",", fixed = TRUE)[[1]]
  if (!all(models %in% MODELS)) stop("--models must be among ", paste(MODELS, collapse = ", "))
  fcs <- lapply(setNames(cohorts, cohorts), function(c) read_feature_cols(file.path(argv$model_root, c, "feature_cols.json")))
  parts <- list.files(argv$features, "^features_[0-9]+[.]parquet$", full.names = TRUE)
  parts <- parts[natural_order(parts)]
  if (!length(parts)) stop("no features_<k>.parquet in ", argv$features)

  # medians of gene_lof and gnomad_MAF over all pairs, for the pairs without a value
  keys <- bind_rows(lapply(parts, read_parquet, col_select = c("variant_id", "gene_id")))
  fill <- fill_values(glof$gene_lof[match(keys$gene_id, glof$gene_id)], maf$gnomad_MAF[match(keys$variant_id, maf$variant_id)])
  out <- list()
  matrices <- list()
  for (f in parts) {
    df <- attach_aux(read_parquet(f), glof, maf, fill)
    o <- df[, intersect(c("variant_id", "SNP", "gene_id", "gene_name"), names(df))]
    for (c in cohorts) {
      fc <- fcs[[c]]
      missing <- setdiff(fc$cols, names(df))
      if (length(missing)) stop("the features lack ", length(missing), " model features, e.g. ", paste(head(missing, 5), collapse = ", "))
      X <- build_X(df, cd, gpn, fc$cols, fc$abscols)$X
      if (c == cohorts[1] && nzchar(argv$out_matrix)) matrices[[f]] <- bind_cols(df[, c("variant_id", "gene_id")], as_tibble(X))
      for (m in models) {
        pred <- rep(NA_real_, nrow(df))
        for (chrom in unique(df$`_chrom`)) {
          i <- which(df$`_chrom` == chrom)
          pred[i] <- predict_cbm(load_cbm(model_file(file.path(argv$model_root, c), m, chrom), length(fc$FEATS)),
                                 X[i, , drop = FALSE])
        }
        o[[paste0("pred_", sub("_mega_eQTL$", "", c), "_", m)]] <- pred      # e.g. pred_Mic_weighted_full
      }
    }
    out[[f]] <- o
  }
  out <- bind_rows(out)
  vroom_write(out, argv$out, delim = "\t", progress = FALSE)
  if (nzchar(argv$out_matrix)) write_parquet(bind_rows(matrices), argv$out_matrix)
  message(sprintf("scored %d variant-gene pairs with %s of %s", nrow(out), paste(models, collapse = ", "),
                  paste(cohorts, collapse = ", ")))
}

steps <- list(prepare = prepare, sequences = sequences, gpn_star = gpn_star, gnomad = gnomad, features = features,
              score = score)
if (is.na(argv$step) || !(argv$step %in% names(steps))) stop("--step must be one of ", paste(names(steps), collapse = ", "))
invisible(steps[[argv$step]](argv))
