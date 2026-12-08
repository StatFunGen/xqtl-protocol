"""Notebook tier: ems_training.ipynb and ems_prediction.ipynb (scEEMS 2.0).

Workers: the R port of scEEMS in code/script/xqtl_modifier_score/ (sceems_train.R, sceems_weight_search.R,
sceems_training_sets.R, sceems_featurize.R; shared code in sceems_common.R) and sceems_release.py (convert).
sceems_enformer.py and sceems_chrombpnet.py run on two real variants, with the Enformer weights (1 GB) that
download_enformer fetches from Hugging Face and the 10 ChromBPNet and BPNet models the two variants need (256 MB),
which the test fetches without a login from the public ghcr.io package statfungen/xqtl-protocol/sceems-chrombpnet-test
(one file per layer, by the SHA-256 in picalm/chrombpnet_models.sha256); both go to pytest's cache folder
(.pytest_cache/d/), so they are downloaded once per checkout. The toy features tests write stand-ins for the two
models' outputs. download_release, download_gpn_star and download_gnomad are not run.

Fixtures (tests/fixtures/sceems; random toy data in the layout of the scEEMS data release, except picalm/, written
once by scripts kept outside the repository):
  release/model_training/  one cell type (Mic_mega_eQTL), 100 training and 100 test pairs on each of chr1-chr4 with
                           8 weakly informative random features (toy groups in columns_dict.pkl, a plain pickle),
                           gene_lof/, gnomad_MAF/, gpn_star/, feature_weights/, and models/: 50-tree CatBoost models
                           trained on the toy pairs, one per model and held-out chromosome, each wrapped in a pickle
                           laid out like the release's CatBoostClassifier .joblib files, with feature_cols.pkl
  release/featurization/   genes.tsv (four chr1 genes and "mash", the trait of the MWE fine-mapping fixture), a
                           six-track targets_human.txt, ChromBPNet peaks, cell-type annotations and ABC links on chr1
  featurized/              the score step's inputs for the chr1 test pairs (features/, gnomad_MAF.tsv, gpn_star.parquet)
  reference/               a random 3 kb chr1 FASTA with GPN-STAR score and calibration tables for it, and
                           chr22_window.fa.gz: GRCh38 chr22 masked to N outside chr22:15,527,001-15,531,000
  variants.tsv             four toy variants (one written with REF and ALT swapped, one deletion)
  finemapping_list.txt     lists ../mash/protocol_example.QtlFineMappingResult.rds, the MWE fine-mapping fixture
  picalm/                  real data around rs10792832 and rs3851179 (chr11), two microglia eQTL variants of PICALM in
                           the scEEMS training data: variants.tsv; chr11_window.fa.gz, GRCh38 chr11 up to 86,400,000
                           masked to N outside 86,050,001-86,265,000 (the sequence Enformer reads around them); the
                           records of the gnomAD AF files of download_gnomad in chr11:86,150,001-86,165,000;
                           release/featurization/ with the release's genes within 1 Mb, ChromBPNet peaks, cell type
                           annotations and ABC links nearby and its Enformer track list; release/model_training/ with
                           the release's columns_dict.pkl and the two variants' training GPN-STAR scores;
                           chrombpnet_models.sha256; and expected/features.parquet: the release's features of the two
                           training pairs (one row per pair and feature)
"""
from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from helpers import ghcr

FIX = "tests/fixtures/sceems"
PICALM = f"{FIX}/picalm"
COH = "Mic_mega_eQTL"
MODELS = ["weighted_full", "unweighted_full", "weighted_restricted"]
CATS = ["CRE", "Enformer", "chromBPNet", "ABC", "TF", "abs_gpn", "gene_lof", "variant_type"]
CHROMBPNET_SCORES = ["log_counts_diff_chrombpnet", "log_probs_diff_abs_sum_chrombpnet", "probs_jsd_diff_chrombpnet"]
# public ghcr.io package of the 10 model files the PICALM variants need, one layer per file
CHROMBPNET_PACKAGE = "statfungen/xqtl-protocol/sceems-chrombpnet-test"


def ok(p):
    assert p.returncode == 0, p.stdout + p.stderr


def toy_genome(repo_root):
    lines = (repo_root / FIX / "reference" / "toy_chr1.fa").read_text().splitlines()
    return "".join(l.strip() for l in lines[1:])


@pytest.fixture(scope="module")
def trained(tmp_path_factory, run_sos, repo_root):
    """`convert`, `train` with chr1 held out and `evaluate`; returns the training --cwd."""
    cwd = tmp_path_factory.mktemp("ems_training")
    common = {"release_dir": repo_root / FIX / "release", "cohort": "Mic", "cwd": cwd,
              "modular_script_dir": repo_root / "code/script"}
    nb = repo_root / "pipeline/ems_training.ipynb"
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "train", {**common, "chromosomes": "1"}))
    ok(run_sos(nb, "evaluate", {**common, "n_boot": 100}))
    return cwd


def test_convert_extracts_models_without_unpickling(trained, repo_root):
    groups = json.loads((trained / "release" / "columns_dict.json").read_text())
    assert groups["diff"] == ["diff"] and groups["distance"] == ["distance_TSS", "abs_distance_TSS"]
    fc = json.loads((trained / "release" / COH / "feature_cols.json").read_text())
    assert fc["FEATS"] == fc["cols"] + ["gpn_star_llr"] and "distance_TSS" not in fc["cols"]
    for m in MODELS:
        for c in range(1, 5):
            cbm = (trained / "release" / COH / f"{m}_chr{c}.cbm").read_bytes()
            pickled = (repo_root / FIX / "release/model_training/models" / COH / f"{m}_chr{c}.joblib").read_bytes()
            assert cbm.startswith(b"CBM1") and cbm in pickled        # the model bytes of the pickle, unchanged


def test_train_writes_three_models_and_test_predictions(trained):
    for m in MODELS:
        assert (trained / "models" / COH / f"{m}_chr1.cbm").exists()
    fc = json.loads((trained / "models" / COH / "feature_cols.json").read_text())
    assert fc["FEATS"][-1] == "gpn_star_llr"
    pred = pd.read_parquet(trained / "test_predictions" / COH / "test_pred_chr1.parquet")
    assert len(pred) == 100 and set(pred["chrom"]) == {"chr1"}
    for m in MODELS:
        assert pred[f"pred_{m}"].between(0, 1).all()
    # the selected category weights change the model: scEEMS differs from the unweighted model
    assert (pred["pred_weighted_full"] - pred["pred_unweighted_full"]).abs().max() > 1e-3


def test_evaluate_pools_heldout_auprc(trained):
    res = json.loads((trained / "test_predictions" / COH / "auprc.json").read_text())
    assert res["n_test"] == 100 and res["n_chromosomes"] == 1 and res["n_boot"] == 100
    for m in MODELS:
        assert 0 < res["pooled_auprc"][m] <= 1
    assert set(res["bootstrap_ci"]) == {"weighted_full_vs_unweighted_full", "weighted_full_vs_weighted_restricted"}


def test_evaluate_published_scores_every_test_chromosome(trained, run_sos, repo_root):
    ok(run_sos(repo_root / "pipeline/ems_training.ipynb", "evaluate_published", {
        "release_dir": repo_root / FIX / "release", "cohort": "Mic", "cwd": trained, "n_boot": 50,
        "modular_script_dir": repo_root / "code/script"}))
    out = trained / "published_models" / COH
    res = json.loads((out / "auprc.json").read_text())
    assert res["n_chromosomes"] == 4 and res["n_test"] == 400
    pred = pd.concat([pd.read_parquet(out / f"test_pred_chr{c}.parquet") for c in range(1, 5)])
    assert sorted(pred["chrom"].unique()) == [f"chr{c}" for c in range(1, 5)]
    assert pred[[f"pred_{m}" for m in MODELS]].notna().all().all()


def test_weight_search_selects_weights_for_each_parity(tmp_path, run_sos, repo_root):
    common = {"release_dir": repo_root / FIX / "release", "cohort": "Mic", "cwd": tmp_path,
              "modular_script_dir": repo_root / "code/script"}
    nb = repo_root / "pipeline/ems_training.ipynb"
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "weight_search", {**common, "n_sobol": 6, "n_gp": 1, "numThreads": 2}))
    out = tmp_path / "weight_search" / COH
    for parity in ("odd", "even"):
        t = pd.read_csv(out / f"trials_{parity}.tsv", sep="\t")
        assert list(t["phase"]) == ["seed"] * 3 + ["sobol"] * 6 + ["gp"]
        assert t["auprc"].between(0, 1).all()
        assert (t.loc[0, [f"w_{c}" for c in CATS]] == 1).all()                 # the first seed: every weight 1
    cfg = json.loads((out / f"best_configs_{COH}.json").read_text())
    for parity in ("odd", "even"):
        t = pd.read_csv(out / f"trials_{parity}.tsv", sep="\t")
        best = cfg[parity]["best"]
        assert cfg[parity]["n_trials"] == 10 and set(best["weights"]) == set(CATS)
        assert all(1 <= w <= 100 for w in best["weights"].values())
        assert best["auprc_in_parity"] == pytest.approx(t.loc[t["phase"] == "gp", "auprc"].max())


def test_score_reproduces_heldout_predictions(trained, run_sos, repo_root, tmp_path):
    # Scoring the featurized chr1 test pairs through the prediction path must give exactly the held-out
    # predictions of training: same features, same models, same feature matrix code.
    common = {"release_dir": repo_root / FIX / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "score", {**common, "features_dir": repo_root / FIX / "featurized", "trained_models": trained,
                             "cell_types": ["Mic"], "models": MODELS}))
    got = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
    assert len(got) == 100 and (tmp_path / "feature_matrix.parquet").exists()
    ref = pd.read_parquet(trained / "test_predictions" / COH / "test_pred_chr1.parquet")
    m = ref.merge(got, on=["variant_id", "gene_id"])
    assert len(m) == 100
    for model in MODELS:
        assert (m[f"pred_{model}"] - m[f"pred_Mic_{model}"]).abs().max() < 1e-9


def test_score_with_published_models_matches_their_evaluation(trained, run_sos, repo_root, tmp_path):
    # The same chr1 test pairs scored with the converted published models: the predictions of evaluate_published
    ok(run_sos(repo_root / "pipeline/ems_training.ipynb", "evaluate_published", {
        "release_dir": repo_root / FIX / "release", "cohort": "Mic", "cwd": trained, "n_boot": 50,
        "modular_script_dir": repo_root / "code/script"}))
    common = {"release_dir": repo_root / FIX / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "score", {**common, "features_dir": repo_root / FIX / "featurized", "cell_types": ["Mic"],
                             "models": MODELS}))
    got = pd.read_csv(tmp_path / "predictions.tsv", sep="\t")
    ref = pd.read_parquet(trained / "published_models" / COH / "test_pred_chr1.parquet")
    m = ref.merge(got, on=["variant_id", "gene_id"])
    assert len(m) == 100
    for model in MODELS:
        assert (m[f"pred_{model}"] - m[f"pred_Mic_{model}"]).abs().max() < 1e-9


def test_prepare_and_gpn_star(run_sos, repo_root, tmp_path):
    fix = repo_root / FIX
    common = {"release_dir": fix / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    fasta = fix / "reference" / "toy_chr1.fa"
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    seq = toy_genome(repo_root)
    alt = {"A": "G", "C": "T", "G": "A", "T": "C"}
    snv = {p: f"chr1:{p}:{seq[p - 1]}:{alt[seq[p - 1]]}" for p in (1200, 1500, 1800)}
    ok(run_sos(nb, "prepare", {**common, "variants": fix / "variants.tsv", "fasta": fasta}))
    v = pd.read_csv(tmp_path / "variants.tsv", sep="\t")
    assert list(v["variant_id"]) == [snv[1200], snv[1500], snv[1800], f"chr1:2100:{seq[2099:2102]}:{seq[2099]}"]
    # rs_toy3 was written with REF and ALT swapped and without "chr": oriented to the genome
    assert v.set_index("SNP").loc["rs_toy3", "input_variant"] == f"1:1800:{alt[seq[1799]]}:{seq[1799]}"
    pairs = pd.read_csv(tmp_path / "pairs.tsv", sep="\t")
    assert len(pairs) == 7                                   # 3 given genes + 4 genes within 1 Mb of rs_toy2
    assert set(pairs.loc[pairs["variant_id"] == snv[1500], "gene_id"]) == {
        "ENSG00000100019", "ENSG00000100035", "ENSG00000100036", "ENSG00000100006"}

    ok(run_sos(nb, "gpn_star", {**common, "fasta": fasta,
                                "gpn_star_scores": fix / "reference" / "gpn_star_llr_{chrom}.parquet",
                                "gpn_star_calibration": fix / "reference" / "gpn_star_calibration.parquet"}))
    g = pd.read_parquet(tmp_path / "gpn_star.parquet").set_index("variant_id")
    # an SNV gets llr_calibrated + the neutral mean of its pentanucleotide mutation
    scores = pd.read_parquet(fix / "reference" / "gpn_star_llr_chr1.parquet")
    calib = pd.read_parquet(fix / "reference" / "gpn_star_calibration.parquet").set_index("pentanuc_mut")
    a1200 = alt[seq[1199]]
    s = scores[(scores["pos"] == 1200) & (scores["alt"] == a1200)]["llr_calibrated"].item()
    assert abs(g.loc[snv[1200], "gpn_star_llr"] - (s + calib.loc[seq[1197:1202] + "_" + a1200, "llr_neutral_mean"])) < 1e-6
    assert g.loc[snv[1200], "source"] == "gpn-star-scores"
    assert (g.loc[[i for i in g.index if i.startswith("chr1:2100:")], "source"] == "none").all()   # no score for deletions


def records(f):
    """{record name: sequence} of a gzipped FASTA written by the sequences workflow"""
    x = gzip.open(f, "rt").read().split("\n")
    return dict(zip([n[1:] for n in x[0::2]], x[1::2]))


def stand_in_model_outputs(sq):
    """Stand-ins for the outputs of the two models on the toy sequences: Enformer reference sums 10*track + record
    index, alternate lower by (track+1)/2; ChromBPNet scores +-0.1*(k+1) for the k-th pair."""
    names = list(records(sq / "enformer_1.fa.gz"))
    cols = {"sequence": names}
    for j in range(6):
        cols[str(j)] = [float(10 * j + i // 2) - (0.5 * (j + 1) if n.endswith("|alt") else 0) for i, n in enumerate(names)]
    pd.DataFrame(cols).to_parquet(sq / "enformer_1.parquet", index=False)
    pairs = pd.read_csv(sq / "chrombpnet_pairs.tsv", sep="\t")
    score = [(-1) ** k * 0.1 * (k + 1) for k in range(len(pairs))]
    pd.DataFrame({"pair": pairs["pair"], "log_counts_diff_chrombpnet": score,
                  "log_probs_diff_abs_sum_chrombpnet": [20 * s for s in score],
                  "probs_jsd_diff_chrombpnet": [s / 10 for s in score]}).to_csv(sq / "chrombpnet_1.tsv", sep="\t", index=False)
    return pairs, score


def test_sequences_and_features(run_sos, repo_root, tmp_path):
    fix = repo_root / FIX
    common = {"release_dir": fix / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    fasta = fix / "reference" / "toy_chr1.fa"
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    seq = toy_genome(repo_root)
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "prepare", {**common, "variants": fix / "variants.tsv", "fasta": fasta}))
    ok(run_sos(nb, "sequences", {**common, "fasta": fasta}))
    sq = tmp_path / "sequences"

    # Enformer: the central 196,608 bp of the 393,216 bp window centred on the variant; outside the toy chr1, N
    enf = records(sq / "enformer_1.fa.gz")
    assert len(enf) == 8 and all(len(s) == 196608 for s in enf.values())
    snv = [v for v in enf if v.endswith("|ref") and v.startswith("chr1:1200:")][0][:-4]
    lead = 98304 - 1199                                      # the window starts 98,304 bp before position 1200
    assert enf[snv + "|ref"] == "N" * lead + seq + "N" * (196608 - lead - len(seq))
    diff = [i for i, (a, b) in enumerate(zip(enf[snv + "|ref"], enf[snv + "|alt"])) if a != b]
    assert diff == [lead + 1199] and enf[snv + "|alt"][lead + 1199] == snv.split(":")[3]
    # ChromBPNet: 2,114 bp centred on each peak whose centre is within 1,024 bp of the variant
    pairs = pd.read_csv(sq / "chrombpnet_pairs.tsv", sep="\t")
    assert (pairs["distance"].abs() <= 1024).all() and len(pairs) == 14
    cbp = records(sq / "chrombpnet_1.fa.gz")
    assert len(cbp) == 28 and all(len(s) == 2114 for s in cbp.values())

    pairs, score = stand_in_model_outputs(sq)
    ok(run_sos(nb, "features", common))
    f = pd.read_parquet(tmp_path / "features" / "features_1.parquet").set_index(["variant_id", "gene_id"])
    assert len(f) == 7
    assert (f["diff_32_ENCFF00TOY0"] == 0.5).all() and (f["diff_32_ENCFF00TOY2"] == 1.5).all()   # reference - alternate
    assert "diff_32_ENCFF00TOY1" not in f.columns                                                   # no CAGE tracks
    assert (f["max_microglia_TF_score"] == 1.5).all() and (f["none-none-microglia"] == 1).all()     # SPI1 track
    r = f.xs("ENSG00000100019", level="gene_id")
    v1200 = [v for v in r.index if v.startswith("chr1:1200:")][0]
    assert r.loc[v1200, "microglia_atac"] == 1 and r.loc[v1200, "distance_TSS"] == -200
    assert r.loc[v1200, "ABC_score_microglia"] == 0.3
    # per variant: max (>= 0), min (<= 0) and largest absolute value over its peaks
    s = pairs.assign(score=score)
    for v, g in s[(s["cell_type"] == "microglia") & (s["assay"] == "H3K27ac")].groupby("variant_id"):
        got = f.xs(v, level="variant_id").iloc[0]
        assert got["microglia-log_counts_diff_chrombpnet_abs_max_H3K27ac"] == pytest.approx(g["score"].abs().max())
        assert got["microglia-log_counts_diff_chrombpnet_max_H3K27ac"] == pytest.approx(max(g["score"].max(), 0))
        assert got["microglia-log_counts_diff_chrombpnet_min_H3K27ac"] == pytest.approx(min(g["score"].min(), 0))
    assert (f["oligodendrocyte-log_counts_diff_chrombpnet_abs_max_ATAC"] == 0).all()   # no oligodendrocyte peak nearby


def test_sequences_reuse_earlier_scores(run_sos, repo_root, tmp_path):
    # sequences keeps the model scores of every sequence scored before, matched by its letters, so a changed variant
    # list costs only the new variants, and a changed genome base rescores exactly the sequences that contain it
    fix = repo_root / FIX
    common = {"release_dir": fix / "release", "cwd": tmp_path, "modular_script_dir": repo_root / "code/script"}
    fasta = fix / "reference" / "toy_chr1.fa"
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    sq = tmp_path / "sequences"
    rows = (fix / "variants.tsv").read_text().splitlines()
    three, four = tmp_path / "three.tsv", tmp_path / "four.tsv"
    three.write_text("\n".join(rows[:4]) + "\n")                # without rs_toy4, the deletion
    four.write_text("\n".join(rows) + "\n")
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "prepare", {**common, "variants": three, "fasta": fasta}))
    ok(run_sos(nb, "sequences", {**common, "fasta": fasta}))
    pairs, score = stand_in_model_outputs(sq)
    scores = pd.read_csv(sq / "chrombpnet_1.tsv", sep="\t").merge(pairs, on="pair")
    enf = pd.read_parquet(sq / "enformer_1.parquet").set_index("sequence")
    ok(run_sos(nb, "features", common))
    before = pd.read_parquet(tmp_path / "features" / "features_1.parquet")

    # rs_toy4 added: only its sequences are written; the scores of the others are kept in the chunks numbered 0
    ok(run_sos(nb, "prepare", {**common, "variants": four, "fasta": fasta}))
    ok(run_sos(nb, "sequences", {**common, "fasta": fasta}))
    toy4 = pd.read_csv(tmp_path / "variants.tsv", sep="\t").set_index("SNP").loc["rs_toy4", "variant_id"]
    assert set(records(sq / "enformer_1.fa.gz")) == {f"{toy4}|ref", f"{toy4}|alt"}
    pd.testing.assert_frame_equal(pd.read_parquet(sq / "enformer_0.parquet").set_index("sequence").loc[enf.index], enf)
    pairs4 = pd.read_csv(sq / "chrombpnet_pairs.tsv", sep="\t")
    assert {int(n.split("|")[0]) for n in records(sq / "chrombpnet_1.fa.gz")} == set(pairs4.loc[pairs4["variant_id"] == toy4, "pair"])
    kept = pd.read_csv(sq / "chrombpnet_0.tsv", sep="\t").merge(pairs4, on="pair")
    key = ["cell_type", "assay", "variant_id", "peak_center"]
    pd.testing.assert_frame_equal(kept.set_index(key).sort_index()[CHROMBPNET_SCORES],
                                  scores.set_index(key).sort_index()[CHROMBPNET_SCORES])

    # back to the first three: every score is reused, the two model workflows have nothing to score (and skip
    # without reading a model), and the features are those of the first run
    ok(run_sos(nb, "prepare", {**common, "variants": three, "fasta": fasta}))
    ok(run_sos(nb, "sequences", {**common, "fasta": fasta}))
    assert not list(sq.glob("*.fa.gz"))
    ok(run_sos(nb, "enformer", common))
    ok(run_sos(nb, "chrombpnet", common))
    ok(run_sos(nb, "features", common))
    pd.testing.assert_frame_equal(pd.read_parquet(tmp_path / "features" / "features_0.parquet"), before)

    # the last base of the toy chr1 changed: it lies in the Enformer window of every variant and, of the ChromBPNet
    # windows (2,114 bp around a peak centre), only in those of the neuron ATAC peak centred at 2,150
    lines = fasta.read_text().splitlines()
    lines[-1] = lines[-1][:-1] + {"A": "C", "C": "G", "G": "T", "T": "A"}[lines[-1][-1]]
    genome = tmp_path / "genome.fa"
    genome.write_text("\n".join(lines) + "\n")
    (tmp_path / "genome.fa.fai").write_text(fasta.with_name(fasta.name + ".fai").read_text())
    ok(run_sos(nb, "sequences", {**common, "fasta": genome}))
    assert set(records(sq / "enformer_1.fa.gz")) == set(enf.index) and not (sq / "enformer_0.parquet").exists()
    rescored = {int(n.split("|")[0]) for n in records(sq / "chrombpnet_1.fa.gz")}
    assert rescored == set(pairs.loc[pairs["cell_type"] == "neuron", "pair"]) and len(rescored) < len(pairs)
    assert set(pd.read_csv(sq / "chrombpnet_0.tsv", sep="\t")["pair"]) == set(pairs["pair"]) - rescored


@pytest.fixture(scope="module")
def chrombpnet_models(request, repo_root):
    """The 5 fold models of microglia ATAC (ChromBPNet) and H3K27ac (BPNet), the only ones with a peak within 1,024 bp
    of the PICALM variants, from the public ghcr.io package; kept in pytest's cache folder."""
    files = ghcr.read_sha256sums(repo_root / PICALM / "chrombpnet_models.sha256")
    return ghcr.fetch(CHROMBPNET_PACKAGE, files, Path(request.config.cache.mkdir("sceems_chrombpnet_models")))


@pytest.fixture(scope="module")
def enformer_model(request, run_sos, repo_root):
    """The Enformer weights (1 GB), downloaded from Hugging Face by download_enformer into pytest's cache folder when
    they are not there yet."""
    cache = Path(request.config.cache.mkdir("sceems_enformer"))
    sums = ghcr.read_sha256sums(repo_root / "code/script/xqtl_modifier_score/sceems_huggingface.sha256")
    files = {cache / "huggingface" / name: digest for name, digest in sums.items() if name.startswith("enformer/")}
    if not all(f.is_file() and ghcr.sha256(f) == digest for f, digest in files.items()):
        ok(run_sos(repo_root / "pipeline/ems_prediction.ipynb", "download_enformer", {
            "release_dir": repo_root / PICALM / "release", "cwd": cache, "modular_script_dir": repo_root / "code/script"},
            timeout=3600))
    return cache / "huggingface" / "enformer"


def test_real_variants_get_the_release_features(run_sos, repo_root, tmp_path, chrombpnet_models, enformer_model):
    # rs10792832 and rs3851179, microglia eQTL variants of PICALM in the training data, through every workflow up to
    # features with real sequence, gnomAD records, release files and models: they get the release's training values
    fix = repo_root / PICALM
    featurization = tmp_path / "release" / "featurization"
    featurization.mkdir(parents=True)
    for f in (fix / "release" / "featurization").iterdir():
        (featurization / f.name).symlink_to(f)
    (featurization / "chrombpnet_models").symlink_to(chrombpnet_models)
    (tmp_path / "release" / "model_training").symlink_to(fix / "release" / "model_training")
    out = tmp_path / "out"
    common = {"release_dir": tmp_path / "release", "cwd": out, "modular_script_dir": repo_root / "code/script"}
    nb = repo_root / "pipeline/ems_prediction.ipynb"
    fasta = fix / "chr11_window.fa.gz"
    ok(run_sos(nb, "convert", common))
    ok(run_sos(nb, "prepare", {**common, "variants": fix / "variants.tsv", "fasta": fasta}))

    # gnomAD: the record with the variant's two alleles, not the A>T record (AF 0) at the position of rs10792832
    ok(run_sos(nb, "gnomad", {**common, "gnomad_vcf": fix / "gnomad.genomes.v3.1.sites.{chrom}.AF.vcf.gz"}))
    maf = pd.read_csv(out / "gnomad_MAF.tsv", sep="\t").set_index("variant_id")["gnomad_MAF"].to_dict()
    assert maf == {"chr11:86156833:A:G": 0.695087, "chr11:86157598:T:C": 0.690818}   # the release's gnomad_MAF
    # GPN-STAR: training variants keep the release's training score, without the genome-wide scores
    ok(run_sos(nb, "gpn_star", {**common, "fasta": fasta}))
    gpn = pd.read_parquet(out / "gpn_star.parquet").set_index("variant_id")
    training = pd.read_parquet(fix / "release/model_training/gpn_star/gpn_star_scores_all.parquet").set_index("variant_id")
    assert (gpn["source"] == "training").all()
    assert gpn["gpn_star_llr"].tolist() == pytest.approx(training.loc[gpn.index, "gpn_star_llr"].tolist())

    # ChromBPNet: only microglia ATAC and H3K27ac have a peak centred within 1,024 bp of either variant (the next
    # closest, an astrocyte ATAC peak, is centred 1,066 bp from rs3851179)
    ok(run_sos(nb, "sequences", {**common, "fasta": fasta}))
    pairs = pd.read_csv(out / "sequences" / "chrombpnet_pairs.tsv", sep="\t")
    assert pairs[["pair", "cell_type", "assay", "variant_id", "distance"]].values.tolist() == [
        [1, "microglia", "ATAC", "chr11:86156833:A:G", 47], [2, "microglia", "ATAC", "chr11:86157598:T:C", 812],
        [3, "microglia", "H3K27ac", "chr11:86156833:A:G", -799], [4, "microglia", "H3K27ac", "chr11:86157598:T:C", -34]]
    ok(run_sos(nb, "chrombpnet", common))
    # Enformer on a CPU: one sequence per forward pass, ~4.6 GB of memory
    ok(run_sos(nb, "enformer", {**common, "enformer_model": enformer_model, "batch_size": 1}, timeout=3600))
    ok(run_sos(nb, "features", common))

    got = pd.read_parquet(out / "features" / "features_1.parquet").set_index(["variant_id", "gene_id"])
    exp = pd.read_parquet(fix / "expected" / "features.parquet").pivot(index=["variant_id", "gene_id"],
                                                                         columns="feature", values="value")
    exp.columns.name = None
    assert len(got) == 2 and set(exp.columns) <= set(got.columns)
    got = got.loc[exp.index, exp.columns].astype(float)
    groups = {k: set(v) for k, v in json.loads((out / "release" / "columns_dict.json").read_text()).items()}
    diff = [c for c in exp.columns if c in groups["diff"]]
    tf = [c for c in exp.columns if c in groups["tf"]]
    cbp = [c for c in exp.columns if c in groups["chrombpnet"]]
    # The release's model scores were computed on GPUs (Enformer in TensorFlow, ChromBPNet with TF32 matrix products).
    # On a CPU, an Enformer track difference is off by up to 0.16% of the larger of the track's two 32-bin sums
    # (99.9% within 0.1%), the TF scores built on them by up to 0.023, and the ChromBPNet scores by up to 0.013.
    enf = pd.read_parquet(out / "sequences" / "enformer_1.parquet").set_index("sequence")
    targets = pd.read_csv(fix / "release" / "featurization" / "targets_human.txt", sep="\t")
    track = dict(zip("diff_32_" + targets["identifier"], targets["index"].astype(str)))
    tracks = [track[c] for c in diff]
    for v, g in exp.index:
        scale = np.maximum(enf.loc[f"{v}|ref", tracks].abs().to_numpy(), enf.loc[f"{v}|alt", tracks].abs().to_numpy())
        err = np.abs(got.loc[(v, g), diff].to_numpy() - exp.loc[(v, g), diff].to_numpy()) / scale
        assert err.max() <= 5e-3, f"{v}: an Enformer difference off by {err.max():.2%} of its track's sum"
    assert got[tf].to_numpy().ravel().tolist() == pytest.approx(exp[tf].to_numpy().ravel().tolist(), rel=5e-3, abs=0.05)
    assert got[cbp].to_numpy().ravel().tolist() == pytest.approx(exp[cbp].to_numpy().ravel().tolist(), rel=5e-3, abs=1e-3)
    # the others (cell type annotations, TF calls, ABC, distances and the baseline annotations, 0) are exact
    rest = [c for c in exp.columns if c not in set(diff) | set(tf) | set(cbp)]
    assert len(rest) == 123
    pd.testing.assert_frame_equal(got[rest], exp[rest], check_exact=True)


def test_select_and_assemble_training_sets(run_sos, repo_root, tmp_path):
    fix = repo_root / FIX
    train_cwd, pred_cwd = tmp_path / "training", tmp_path / "featurization"
    tr = {"release_dir": fix / "release", "cohort": "Mic_De_Jager_eQTL", "cwd": train_cwd,
          "modular_script_dir": repo_root / "code/script"}
    fasta = fix / "reference" / "chr22_window.fa.gz"
    ok(run_sos(repo_root / "pipeline/ems_training.ipynb", "select", {
        **tr, "finemapping_list": fix / "finemapping_list.txt", "context": "Mic_De_Jager_eQTL", "fasta": fasta}))
    sel = pd.read_csv(train_cwd / "training_sets" / "Mic_De_Jager_eQTL.selected_pairs.tsv", sep="\t")
    # the MWE fit has one 95% credible set (top PIP 0.81): its members with PIP > 0.05 whose alleles match GRCh38
    # are the train positives, and the one variant with PIP < 0.01 that matches is the only negative to draw
    assert set(sel["split"]) == {"train"} and (sel["gene_id"] == "mash").all()
    assert sel["label"].sum() == 3 and (sel.loc[sel["label"] == 1, "pip"] > 0.05).all()
    assert (sel["label"] == 0).sum() == 1 and (sel.loc[sel["label"] == 0, "pip"] < 0.01).all()

    # featurize the pairs as scEEMS Prediction would; the features themselves come from the test (no models here)
    pr = {"release_dir": fix / "release", "cwd": pred_cwd, "modular_script_dir": repo_root / "code/script"}
    ok(run_sos(repo_root / "pipeline/ems_prediction.ipynb", "prepare", {
        **pr, "variants": train_cwd / "training_sets" / "Mic_De_Jager_eQTL.training_variants.tsv", "fasta": fasta}))
    v = pd.read_csv(pred_cwd / "variants.tsv", sep="\t")
    feat = pd.read_csv(pred_cwd / "pairs.tsv", sep="\t").merge(v, on="variant_id")
    feat["diff"] = range(len(feat))
    (pred_cwd / "features").mkdir()
    feat.to_parquet(pred_cwd / "features" / "features_1.parquet", index=False)
    pd.DataFrame({"part": ["features_1.parquet"], "pairs": [len(feat)]}).to_csv(
        pred_cwd / "features" / "features.tsv", sep="\t", index=False)
    assert (v["variant_id"] != v["input_variant"]).any()          # prepare oriented some to GRCh38

    ok(run_sos(repo_root / "pipeline/ems_training.ipynb", "assemble", {**tr, "featurization_dir": pred_cwd}))
    manifest = pd.read_csv(train_cwd / "training_sets" / "Mic_De_Jager_eQTL.training_sets.tsv", sep="\t")
    assert manifest[["split", "chrom", "pairs", "positives"]].values.tolist() == [["train", "chr22", 4, 3]]
    t = pd.read_parquet(train_cwd / "training_sets" / manifest.loc[0, "file"])
    assert len(t) == 4 and t["label"].sum() == 3 and set(t["variant_id"]) == set(v["variant_id"])
    assert sorted(t["pip"]) == sorted(sel["pip"])
