#!/usr/bin/env python
"""ChromBPNet variant effects of the variant-peak pairs written by sceems_featurize.R --step sequences (scEEMS 2.0).

The records of --fasta come in reference/alternate pairs of 2,114 bp centred on a peak, each named
<pair>|<cell type>|<assay>|ref or ...|alt. Each pair is predicted by the 5 fold models of its cell type and assay
from the scEEMS data release, as for the training data: ChromBPNet without its bias model for ATAC (.h5) and
BPNet for H3K27ac and H3K4me3 (pickled bpnet-lite models, read with PyTorch's weights-only loader and an allowlist
of the classes they contain). Per model
    log_counts_diff_chrombpnet         alternate - reference predicted log counts
    log_probs_diff_abs_sum_chrombpnet  sum over positions of |log alternate - log reference profile probability|,
                                       signed like log_counts_diff
    probs_jsd_diff_chrombpnet          Jensen-Shannon distance of the two profiles, signed like log_counts_diff
and each score is averaged over the 5 models. One-hot encoding: A, C, G, T; other letters (N) 0. A GPU is used
when PyTorch finds one.

usage:  python sceems_chrombpnet.py --models-dir DIR --fasta chrombpnet_<k>.fa.gz --out chrombpnet_<k>.tsv
            [--device cuda|cpu] [--batch-size 64]
output: TSV with pair and the three scores
"""
import argparse
import csv
import gzip
import sys

import numpy as np
import torch
from bpnetlite import BPNet
from bpnetlite.bpnet import ControlWrapper
from bpnetlite.logging import Logger
from scipy.spatial.distance import jensenshannon
from tangermeme.utils import one_hot_encode

FOLDS = 5
IGNORE = list("QWERYUIOPSDFHJKLZXVBNM")           # one-hot encoded as 0 (e.g. N)
SCORES = ["log_counts_diff_chrombpnet", "log_probs_diff_abs_sum_chrombpnet", "probs_jsd_diff_chrombpnet"]
SAFE_GLOBALS = [BPNet, Logger, torch.nn.Conv1d, torch.nn.ReLU, torch.nn.Linear, torch.nn.ModuleList,
                (np._core.multiarray.scalar, "numpy.core.multiarray.scalar"), np.dtype, np.dtypes.Float32DType, set]

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--models-dir", required=True, help="featurization/chrombpnet_models of the data release")
ap.add_argument("--fasta", required=True, help="gzipped FASTA of sceems_featurize.R --step sequences")
ap.add_argument("--out", required=True, help="output TSV")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batch-size", type=int, default=64, help="sequences per forward pass")
a = ap.parse_args()
torch.set_float32_matmul_precision("high")         # as the scoring of the training data
torch.backends.cuda.matmul.allow_tf32 = True


def load_models(cell, assay):
    """The 5 fold models: ChromBPNet without its bias model (ATAC) or BPNet (histone marks)."""
    if assay == "ATAC":
        return [BPNet.from_chrombpnet(f"{a.models_dir}/ATAC_{cell}_fold_{f}.chrombpnet_nobias.h5").to(a.device).eval()
                for f in range(FOLDS)]
    with torch.serialization.safe_globals(SAFE_GLOBALS):
        return [ControlWrapper(torch.load(f"{a.models_dir}/{assay}_{cell}_fold_{f}.final.torch", map_location=a.device,
                                          weights_only=True)).to(a.device).eval() for f in range(FOLDS)]


def predict(model, seqs):
    """Profile probabilities (n, 1000) and predicted log counts (n,)."""
    x = torch.stack([one_hot_encode(s, ignore=IGNORE).to(torch.float32) for s in seqs]).to(a.device)
    profile, counts = model(x)
    return torch.softmax(profile.squeeze(1), dim=1).cpu().numpy(), counts.cpu().numpy().reshape(-1)


records = {}                                          # (cell, assay) -> {pair: {"ref": seq, "alt": seq}}
with gzip.open(a.fasta, "rt") as fh:
    name = None
    for line in fh:
        if line.startswith(">"):
            name = line[1:].rstrip("\n").split("|")
        else:
            pair, cell, assay, allele = name
            records.setdefault((cell, assay), {}).setdefault(int(pair), {})[allele] = line.rstrip("\n")

rows = []
with torch.no_grad():
    for (cell, assay), pairs in records.items():
        ids = sorted(pairs)
        if any(set(pairs[i]) != {"ref", "alt"} for i in ids):
            sys.exit(f"{a.fasta}: a {cell} {assay} pair lacks its reference or alternate sequence")
        total = np.zeros((len(ids), 3))
        for model in load_models(cell, assay):
            for i in range(0, len(ids), a.batch_size):
                batch = ids[i:i + a.batch_size]
                ref_prob, ref_count = predict(model, [pairs[p]["ref"] for p in batch])
                alt_prob, alt_count = predict(model, [pairs[p]["alt"] for p in batch])
                counts = alt_count - ref_count
                probs = np.sum(np.abs(np.log(alt_prob) - np.log(ref_prob)), axis=1) * np.sign(counts)
                jsd = np.array([jensenshannon(x, y) for x, y in zip(alt_prob, ref_prob)]) * np.sign(counts)
                total[i:i + len(batch)] += np.stack([counts, probs, jsd], axis=1)
        rows += [[p, *(total[k] / FOLDS)] for k, p in enumerate(ids)]

with open(a.out, "w", newline="") as fh:
    w = csv.writer(fh, delimiter="\t", lineterminator="\n")
    w.writerow(["pair"] + SCORES)
    w.writerows(sorted(rows))
print(f"{a.out}: {len(rows)} variant-peak pairs on {a.device}")
