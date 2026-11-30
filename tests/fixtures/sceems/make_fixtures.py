#!/usr/bin/env python
"""Write the toy scEEMS fixtures (random data in the layout of the scEEMS data release).

Run from the repository root:  python tests/fixtures/sceems/make_fixtures.py

release/        a toy scEEMS data release (layout of syn77875113), one cell type (Mic_mega_eQTL)
  model_training/train/, train_restricted/  chr2 training pairs
  model_training/test/                       chr1 test pairs
  model_training/columns_dict/, gene_lof/, gnomad_MAF/, gpn_star/, feature_weights/
  featurization/genes.tsv                    genes the prepare step pairs variants with
featurized/     the inputs of the score step for the chr1 test pairs (features.parquet,
                gnomad_MAF.tsv, gpn_star.tsv), as the featurization steps write them
reference/      a 3 kb toy chr1 FASTA, GPN-STAR score and calibration tables, a gnomAD-style VCF
variants.tsv    four variants to prepare and score
"""
import json
import os
import pickle
import shutil

import numpy as np
import pandas as pd
import pysam

OUT = "tests/fixtures/sceems"
COH = "Mic_mega_eQTL"
rng = np.random.default_rng(9448)

rel = f"{OUT}/release/model_training"
for d in ("train", "train_restricted", "test"):
    os.makedirs(f"{rel}/{d}/{COH}", exist_ok=True)
for d in ("columns_dict", "gene_lof", "gnomad_MAF", "gpn_star", "feature_weights"):
    os.makedirs(f"{rel}/{d}", exist_ok=True)

# toy variant-gene pairs: one column per feature group, 200 pairs per chromosome
GROUPS = {"distance": ["distance_TSS", "abs_distance_TSS"], "ABC": ["ABC_score"], "celltype": ["celltype_score"],
          "baseline": ["baseline_score"], "chrombpnet_positive": ["chrombpnet_positive"], "diff": ["diff"],
          "tf_positive": ["tf_positive"]}
GENES = [f"ENSG00000{100000 + i}" for i in range(50)]


def pairs(chrom, n=200):
    bp = 1000 + 37 * np.arange(n)
    ref = rng.choice(list("ACGT"), n)
    alt = np.array([rng.choice([b for b in "ACGT" if b != r]) for r in ref])
    vid = [f"chr{chrom}:{p}:{r}:{a}" for p, r, a in zip(bp, ref, alt)]
    label = rng.integers(0, 2, n)
    d = pd.DataFrame({"variant_id": vid, "gene_id": rng.choice(GENES, n), "CHR": chrom, "BP": bp, "REF": ref,
                      "ALT": alt, "SNP": vid, "pip": np.where(label == 1, rng.uniform(0.1, 1, n), rng.uniform(0, 0.1, n)),
                      "label": label})
    for cols in GROUPS.values():
        for c in cols:
            d[c] = rng.normal(0, 1, n) + 0.5 * label        # weakly informative
    return d


train, test = pairs(2), pairs(1)
train.to_parquet(f"{rel}/train/{COH}/annotated_data_{COH}_chr2.parquet", index=False)
train[(train["label"] == 0) | (train["pip"] > 0.5)].to_parquet(
    f"{rel}/train_restricted/{COH}/annotated_data_{COH}_chr2.parquet", index=False)
test.to_parquet(f"{rel}/test/{COH}/annotated_data_{COH}_chr1.parquet", index=False)

with open(f"{rel}/columns_dict/columns_dict.pkl", "wb") as fh:
    pickle.dump(GROUPS, fh, protocol=4)
pd.DataFrame({"ensg": GENES, "post_mean": rng.uniform(0.01, 1, len(GENES)).round(4)}).to_excel(
    f"{rel}/gene_lof/41588_2024_1820_MOESM4_ESM.xlsx", sheet_name="Supplementary Table 1", index=False)
for c, d in ((1, test), (2, train)):
    pd.DataFrame({"variant_id": d["variant_id"], "gnomad_MAF": rng.uniform(0, 0.5, len(d)).round(4)}).to_csv(
        f"{rel}/gnomad_MAF/gnomad_MAF_chr{c}.tsv", sep="\t", index=False)

ids = pd.concat([train["variant_id"], test["variant_id"]]).drop_duplicates().sort_values()
ids = ids[rng.random(len(ids)) > 0.1]                          # some variants without a GPN-STAR score
pd.DataFrame({"variant_id": ids.to_numpy(), "gpn_star_llr": rng.normal(0, 2, len(ids)).round(4)}).to_parquet(
    f"{rel}/gpn_star/gpn_star_scores_all.parquet", index=False)

cats = ["CRE", "Enformer", "chromBPNet", "ABC", "TF", "abs_gpn", "gene_lof", "variant_type"]
weights = {p: {"best": {"weights": {c: w for c, w in zip(cats, ws)}}}
           for p, ws in (("odd", [2, 4, 3, 1, 2, 1.5, 1, 1]), ("even", [3, 2, 4, 1, 1, 2, 1, 1]))}
with open(f"{rel}/feature_weights/best_configs_{COH}.json", "w") as fh:
    json.dump({"cohort": COH, **weights}, fh, indent=2)

# ---- featurized chr1 test pairs: the inputs of the score step
fz = f"{OUT}/featurized"
os.makedirs(fz, exist_ok=True)
feat = test.drop(columns=["label", "pip"]).copy()
feat["gene_name"] = feat["gene_id"].str.replace("ENSG00000", "GENE", regex=False)
feat.to_parquet(f"{fz}/features.parquet", index=False)
shutil.copy(f"{rel}/gnomad_MAF/gnomad_MAF_chr1.tsv", f"{fz}/gnomad_MAF.tsv")
g = pd.read_parquet(f"{rel}/gpn_star/gpn_star_scores_all.parquet")
g = g[g["variant_id"].str.startswith("chr1:")].assign(source="training")
g.to_csv(f"{fz}/gpn_star.tsv", sep="\t", index=False)

# ---- reference files for prepare, gpn_star and gnomad
ref = f"{OUT}/reference"
os.makedirs(ref, exist_ok=True)
seq = "".join(rng.choice(list("ACGT"), 3000))
with open(f"{ref}/toy_chr1.fa", "w") as fh:
    fh.write(">chr1\n" + "\n".join(seq[i:i + 60] for i in range(0, len(seq), 60)) + "\n")
pysam.faidx(f"{ref}/toy_chr1.fa")

alt = {"A": "G", "C": "T", "G": "A", "T": "C"}
rows = [("chr1", 1200, seq[1199], alt[seq[1199]], "rs_toy1", "ENSG00000100019"),
        ("chr1", 1500, seq[1499], alt[seq[1499]], "rs_toy2", ""),
        ("1", 1800, alt[seq[1799]], seq[1799], "rs_toy3", "ENSG00000100035"),     # REF/ALT written swapped
        ("chr1", 2100, seq[2099:2102], seq[2099], "rs_toy4", "ENSG00000100036")]  # deletion
pd.DataFrame(rows, columns=["chrom", "pos", "ref", "alt", "name", "gene_id"]).to_csv(
    f"{OUT}/variants.tsv", sep="\t", index=False)

os.makedirs(f"{OUT}/release/featurization", exist_ok=True)
pd.DataFrame({"gene_id": ["ENSG00000100019", "ENSG00000100035", "ENSG00000100036", "ENSG00000100006"],
              "gene_name": ["GENE00100019", "GENE00100035", "GENE00100036", "GENE00100006"],
              "chrom": ["chr1"] * 4, "gene_TSS": [1000.0, 1700.0, 2600.0, 2900.0]}).to_csv(
    f"{OUT}/release/featurization/genes.tsv", sep="\t", index=False)

# GPN-STAR: published per-chromosome scores (pos, ref, alt, llr_calibrated) and the calibration table
snv = [(p, seq[p - 1], b) for p in (1200, 1500, 1800) for b in "ACGT" if b != seq[p - 1]]
pd.DataFrame({"pos": [s[0] for s in snv], "ref": [s[1] for s in snv], "alt": [s[2] for s in snv],
              "llr_calibrated": rng.normal(0, 1, len(snv)).round(4)}).to_parquet(f"{ref}/gpn_star_llr_chr1.parquet", index=False)
pent = sorted({seq[p - 3:p + 2] + "_" + b for p, _, b in snv})
pd.DataFrame({"pentanuc_mut": pent, "llr_neutral_mean": rng.normal(0, 0.2, len(pent)).round(4)}).to_parquet(
    f"{ref}/gpn_star_calibration.parquet", index=False)

# gnomAD-style VCF: INFO/AF for two of the variants
vcf = f"{ref}/toy_gnomad.chr1.vcf"
with open(vcf, "w") as fh:
    fh.write("##fileformat=VCFv4.2\n##contig=<ID=chr1,length=3000>\n"
             '##INFO=<ID=AF,Number=A,Type=Float,Description="Allele frequency">\n'
             "#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\n")
    fh.write(f"chr1\t1200\t.\t{seq[1199]}\t{alt[seq[1199]]}\t.\tPASS\tAF=0.0123\n")
    fh.write(f"chr1\t1800\t.\t{seq[1799]}\t{alt[seq[1799]]}\t.\tPASS\tAF=0.25\n")
pysam.tabix_index(vcf, preset="vcf", force=True)
print("wrote", OUT)
