#!/usr/bin/env python
"""Enformer predictions of the sequences written by sceems_featurize.R --step sequences (scEEMS 2.0).

Every sequence of --fasta (196,608 bp: the part of the 393,216 bp window centred on a variant that Enformer uses)
is predicted by the published Enformer model in its PyTorch port (enformer-pytorch; weights
EleutherAI/enformer-official-rough): 5,313 human tracks over 896 bins of 128 bp. The output is, per sequence and
track, the sum over the central 32 bins; sceems_featurize.R --step features takes reference minus alternate, the
diff_32 features. Sequences are one-hot encoded as for the training data (kipoiseq): A, C, G, T; N = 0.25 each;
other letters 0. A GPU is used when PyTorch finds one.

usage:  python sceems_enformer.py --model DIR --fasta enformer_<k>.fa.gz --out enformer_<k>.parquet
            [--device cuda|cpu] [--batch-size 2]
output: parquet with the column sequence (the FASTA record name) and one column per track, named by its index
        in targets_human.txt (0-5312)
"""
import argparse
import gzip
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from enformer_pytorch import Enformer

LENGTH = 196_608
N_BINS = 896
CENTRAL_BINS = 32

ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--model", required=True, help="directory of the Enformer weights (config.json, pytorch_model.bin)")
ap.add_argument("--fasta", required=True, help="gzipped FASTA of sceems_featurize.R --step sequences")
ap.add_argument("--out", required=True, help="output parquet")
ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
ap.add_argument("--batch-size", type=int, default=2, help="sequences per forward pass")
a = ap.parse_args()
torch.backends.cuda.matmul.allow_tf32 = True          # TensorFlow's default on GPUs, used for the training data
torch.backends.cudnn.allow_tf32 = True

names, seqs = [], []
with gzip.open(a.fasta, "rt") as fh:
    for line in fh:
        if line.startswith(">"):
            names.append(line[1:].rstrip("\n"))
        else:
            seqs.append(line.rstrip("\n"))
if len(names) != len(seqs) or any(len(s) != LENGTH for s in seqs):
    sys.exit(f"{a.fasta}: expected one-line records of {LENGTH} bp")

table = np.zeros((256, 4), dtype=np.float32)
table[np.frombuffer(b"ACGT", dtype=np.uint8)] = np.eye(4, dtype=np.float32)
table[ord("N")] = 0.25

# use_tf_gamma: the positional basis of the TensorFlow model; from_pretrained only sets it for the hub name
model = Enformer.from_pretrained(a.model, use_tf_gamma=True).to(a.device).eval()
lo, hi = N_BINS // 2 - CENTRAL_BINS // 2, N_BINS // 2 + CENTRAL_BINS // 2
sums = []
with torch.no_grad():
    for i in range(0, len(seqs), a.batch_size):
        x = np.stack([table[np.frombuffer(s.encode("ascii"), dtype=np.uint8)] for s in seqs[i:i + a.batch_size]])
        y = model(torch.from_numpy(x).to(a.device), head="human")             # (batch, 896, 5313)
        sums.append(y[:, lo:hi, :].sum(dim=1).cpu().numpy())
sums = np.concatenate(sums) if sums else np.zeros((0, 5313), dtype=np.float32)
pq.write_table(pa.table({"sequence": names, **{str(j): sums[:, j] for j in range(sums.shape[1])}}), a.out)
print(f"{a.out}: {len(names)} sequences on {a.device}")
