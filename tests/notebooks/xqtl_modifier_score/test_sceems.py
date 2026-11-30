"""Notebook tier: ems_training.ipynb and ems_prediction.ipynb (scEEMS 2.0).

Workers: the scEEMS scripts in code/script/xqtl_modifier_score/sceems/ (train_loco.py,
evaluate_auprc.py, featurization/1_prepare_variants.py ... 7_score_variants.py).

Fixtures (tests/fixtures/sceems, written by make_fixtures.py): a toy data release with one
cell type (Mic_mega_eQTL, chr2 training and chr1 test pairs, 8 random features), the chr1
test pairs as already featurized score inputs, a 3 kb toy chr1 FASTA, GPN-STAR tables and a
gnomAD-style VCF. Enformer, ChromBPNet and the feature assembly need the real release and
their own environments, so they are not run here.
"""
from __future__ import annotations

import json

import pandas as pd
import pytest

FIX = "tests/fixtures/sceems"
MODELS = ["weighted_full", "unweighted_full", "weighted_restricted"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory, run_sos, repo_root):
    """`train` with chr1 held out, then `evaluate`; returns the training --cwd."""
    cwd = tmp_path_factory.mktemp("ems_training")
    common = {"release_dir": repo_root / FIX / "release", "cohort": "Mic", "cwd": cwd,
              "modular_script_dir": repo_root / "code/script"}
    p = run_sos(repo_root / "pipeline/ems_training.ipynb", "train", {**common, "chromosomes": "1"})
    assert p.returncode == 0, p.stdout + p.stderr
    p = run_sos(repo_root / "pipeline/ems_training.ipynb", "evaluate", {**common, "n_boot": 100})
    assert p.returncode == 0, p.stdout + p.stderr
    return cwd


def test_train_writes_three_models_and_test_predictions(trained):
    out = trained / "Mic_mega_eQTL"
    for m in MODELS:
        assert (out / "models" / f"{m}_chr1.joblib").exists()
    assert (out / "models" / "feature_cols.pkl").exists()
    pred = pd.read_parquet(out / "test_predictions" / "test_pred_chr1.parquet")
    assert len(pred) == 200 and set(pred["chrom"]) == {"chr1"}
    for m in MODELS:
        assert pred[f"pred_{m}"].between(0, 1).all()
    # the selected category weights change the model: scEEMS differs from the unweighted model
    assert (pred["pred_weighted_full"] - pred["pred_unweighted_full"]).abs().max() > 1e-3


def test_evaluate_pools_heldout_auprc(trained):
    res = json.loads((trained / "Mic_mega_eQTL" / "test_predictions" / "auprc.json").read_text())
    assert res["n_test"] == 200 and res["n_chromosomes"] == 1 and res["n_boot"] == 100
    for m in MODELS:
        assert 0 < res["pooled_auprc"][m] <= 1
    assert set(res["bootstrap_ci"]) == {"weighted_full_vs_unweighted_full", "weighted_full_vs_weighted_restricted"}


def test_score_reproduces_heldout_predictions(trained, run_sos, repo_root, tmp_path):
    # Scoring the featurized chr1 test pairs through the prediction path must give exactly the
    # held-out predictions of training: same features, same models, same feature matrix code.
    p = run_sos(repo_root / "pipeline/ems_prediction.ipynb", "score", {
        "features_dir": repo_root / FIX / "featurized", "trained_models": trained, "cell_types": ["Mic"],
        "models": MODELS, "release_dir": repo_root / FIX / "release", "cwd": tmp_path,
        "modular_script_dir": repo_root / "code/script"})
    assert p.returncode == 0, p.stdout + p.stderr
    got = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
    assert len(got) == 200
    assert (tmp_path / "feature_matrix.parquet").exists()
    ref = pd.read_parquet(trained / "Mic_mega_eQTL" / "test_predictions" / "test_pred_chr1.parquet")
    m = ref.merge(got, on=["variant_id", "gene_id"])
    assert len(m) == 200
    for model in MODELS:
        assert (m[f"pred_{model}"] - m[f"pred_Mic_{model}"]).abs().max() < 1e-9


def test_prepare_gpn_star_gnomad(run_sos, repo_root, tmp_path):
    fix = repo_root / FIX
    common = {"release_dir": fix / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    fasta = fix / "reference" / "toy_chr1.fa"
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    seq = "".join(l.strip() for l in fasta.read_text().splitlines()[1:])
    alt = {"A": "G", "C": "T", "G": "A", "T": "C"}
    snv = {p: f"chr1:{p}:{seq[p - 1]}:{alt[seq[p - 1]]}" for p in (1200, 1500, 1800)}
    p = run_sos(nb, "prepare", {**common, "variants": fix / "variants.tsv", "fasta": fasta})
    assert p.returncode == 0, p.stdout + p.stderr
    v = pd.read_csv(tmp_path / "variants.tsv", sep="\t")
    assert list(v["variant_id"]) == [snv[1200], snv[1500], snv[1800], f"chr1:2100:{seq[2099:2102]}:{seq[2099]}"]
    # rs_toy3 was written with REF and ALT swapped and without "chr": oriented to the genome
    assert v.set_index("SNP").loc["rs_toy3", "input_variant"] == f"1:1800:{alt[seq[1799]]}:{seq[1799]}"
    pairs = pd.read_csv(tmp_path / "pairs.tsv", sep="\t")
    assert len(pairs) == 7                                   # 3 given genes + 4 genes within 1 Mb of rs_toy2
    assert set(pairs.loc[pairs["variant_id"] == snv[1500], "gene_id"]) == {
        "ENSG00000100019", "ENSG00000100035", "ENSG00000100036", "ENSG00000100006"}

    p = run_sos(nb, "gpn_star", {**common, "fasta": fasta,
                                 "gpn_star_scores": fix / "reference" / "gpn_star_llr_{chrom}.parquet",
                                 "gpn_star_calibration": fix / "reference" / "gpn_star_calibration.parquet"})
    assert p.returncode == 0, p.stdout + p.stderr
    g = pd.read_csv(tmp_path / "gpn_star.tsv", sep="\t").set_index("variant_id")
    # an SNV gets llr_calibrated + the neutral mean of its pentanucleotide mutation
    scores = pd.read_parquet(fix / "reference" / "gpn_star_llr_chr1.parquet")
    calib = pd.read_parquet(fix / "reference" / "gpn_star_calibration.parquet").set_index("pentanuc_mut")
    a1200 = alt[seq[1199]]
    s = scores[(scores["pos"] == 1200) & (scores["alt"] == a1200)]["llr_calibrated"].item()
    assert abs(g.loc[snv[1200], "gpn_star_llr"] - (s + calib.loc[seq[1197:1202] + "_" + a1200, "llr_neutral_mean"])) < 1e-9
    assert (g.loc[[i for i in g.index if i.startswith("chr1:2100:")], "source"] == "none").all()   # no score for deletions

    p = run_sos(nb, "gnomad", {**common, "gnomad_vcf": fix / "reference" / "toy_gnomad.{chrom}.vcf.gz"})
    assert p.returncode == 0, p.stdout + p.stderr
    maf = pd.read_csv(tmp_path / "gnomad_MAF.tsv", sep="\t").set_index("variant_id")["gnomad_MAF"].to_dict()
    assert maf == {snv[1200]: 0.0123, snv[1800]: 0.25}
