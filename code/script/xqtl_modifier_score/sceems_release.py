#!/usr/bin/env python
"""One-time conversion of the scEEMS data release's Python pickles into files R reads (scEEMS 2.0).

    MODELS_DIR/<cohort>/<model>_chr<N>.joblib  ->  OUT_DIR/<cohort>/<model>_chr<N>.cbm
        the native CatBoost model that each pickled CatBoostClassifier carries as one bytes object, unchanged
    MODELS_DIR/<cohort>/feature_cols.pkl       ->  OUT_DIR/<cohort>/feature_cols.json   (cols, abscols, FEATS)
    COLUMNS_DICT (columns_dict.pkl)            ->  OUT_DIR/columns_dict.json

The pickles are downloads, so nothing in them is ever run: a model pickle is only parsed (pickletools) for the bytes
object that starts with CatBoost's "CBM1" signature, and the two other pickles are read by an unpickler that refuses
every class and function reference, so that only plain data (dicts, lists, strings) loads. Only the Python standard
library is used. sceems_train.R writes retrained models in the same layout, and sceems_common.R's load_cbm() checks
each model's number of features against its feature_cols.json when it loads it.

usage:  python sceems_release.py --columns-dict FILE --out-dir DIR [--models-dir DIR [--cohorts C1,C2,...]]
        without --models-dir only columns_dict.json is written (a release without the published models)
"""
import argparse
import json
import pathlib
import pickle
import pickletools
import re
import sys


class PlainData(pickle.Unpickler):
    """Builds dicts, lists and strings, which need no class or function; a pickle that names one is refused."""

    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"{module}.{name} is not plain data; refusing to read it")


def string_lists(path):
    """A pickled dict of lists of strings."""
    with open(path, "rb") as f:
        try:
            d = PlainData(f).load()
        except (pickle.UnpicklingError, EOFError) as e:
            sys.exit(f"{path}: {e}")
    if not (isinstance(d, dict) and all(isinstance(k, str) and isinstance(v, list) and all(isinstance(s, str) for s in v)
                                        for k, v in d.items())):
        sys.exit(f"{path}: expected a dict of lists of strings")
    return d


def cbm(path):
    """The CatBoost model in a pickled CatBoostClassifier: the one bytes object that starts with b"CBM1"."""
    with open(path, "rb") as f:
        try:
            models = [arg for _, arg, _ in pickletools.genops(f)
                      if isinstance(arg, (bytes, bytearray)) and arg[:4] == b"CBM1"]
        except ValueError as e:
            sys.exit(f"{path}: cannot parse it as a pickle ({e})")
    if len(models) != 1:
        sys.exit(f"{path}: expected one CatBoost model in the pickle, found {len(models)}")
    return bytes(models[0])


def write_json(obj, path):
    path.write_text(json.dumps(obj, indent=2) + "\n")


ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
ap.add_argument("--columns-dict", required=True, help="the release's model_training/columns_dict/columns_dict.pkl")
ap.add_argument("--out-dir", required=True, help="output directory")
ap.add_argument("--models-dir", default="", help="the release's model_training/models (one directory per cohort)")
ap.add_argument("--cohorts", default="", help="comma-separated cohorts of --models-dir; default all")
args = ap.parse_args()

out = pathlib.Path(args.out_dir)
out.mkdir(parents=True, exist_ok=True)
groups = string_lists(args.columns_dict)
write_json(groups, out / "columns_dict.json")
print(f"columns_dict.json: {len(groups)} groups, {sum(len(v) for v in groups.values())} columns")
if args.models_dir:
    src = pathlib.Path(args.models_dir)
    cohorts = args.cohorts.split(",") if args.cohorts else sorted(p.name for p in src.iterdir() if p.is_dir())
    if not cohorts:
        sys.exit(f"no cohort directories in {src}")
    for cohort in cohorts:
        (out / cohort).mkdir(exist_ok=True)
        write_json(string_lists(src / cohort / "feature_cols.pkl"), out / cohort / "feature_cols.json")
        jobs = sorted(p for p in (src / cohort).iterdir() if re.search(r"_chr[0-9]+\.joblib$", p.name))
        if not jobs:
            sys.exit(f"no <model>_chr<N>.joblib files in {src / cohort}")
        for job in jobs:
            (out / cohort / (job.stem + ".cbm")).write_bytes(cbm(job))
        print(f"{cohort}: {len(jobs)} models")
