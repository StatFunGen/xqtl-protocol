# scEEMS scripts

Copied unchanged from [daklab/scEEMS](https://github.com/daklab/scEEMS) at commit `35f1cd3`
(version 2.0.0, the revised manuscript), under its MIT license (`LICENSE`). The xqtl-protocol
modules `code/SoS/xqtl_modifier_score/ems_training.ipynb` and `ems_prediction.ipynb` run them:

| Folder | Scripts | Run by |
|---|---|---|
| `shared/` | `config.py` (path settings), `featurize.py` (the 4,840-feature matrix) | every script |
| `5_model_training/` | `train_loco.py`, `evaluate_auprc.py`, `evaluate_published_models.py` | `ems_training` |
| `featurization/` | `1_prepare_variants.py` to `7_score_variants.py`, `variant_sequence.py` | `ems_prediction` |

The scripts read their paths from a `config.yaml` named by the `SCEEMS_CONFIG` environment
variable; the SoS workflows write that file into `--cwd` for each run.

`environment_enformer.yml` and `environment_chrombpnet.yml` are the two extra conda environments
that `ems_prediction` needs for the Enformer and ChromBPNet scores (TensorFlow and PyTorch). The
other scripts run in the protocol's Python environment (they need `catboost`, `dask` and `pysam`).

To update: copy the same files from a newer scEEMS commit and change the commit above.
