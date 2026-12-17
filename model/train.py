# -*- coding: utf-8 -*-
"""Training of the frozen model.

The model is scikit-learn's HistGradientBoostingClassifier with 300 boosting iterations, no early stopping and a
fixed random seed; learning_rate 0.1 and max_leaf_nodes 31 are the library defaults, and all other settings are left
at their defaults. It is trained on the augmented training set: the synthetic rows (model/augment.py) followed by
the real training rows (training-set recordings with all required inputs), every row labelled by the rule. Missing
values are replaced by the medians of the augmented training set. The extended cross-validation
(evaluation/extended_cv.py) builds every fold's training set with the same function, build_training_set().

Usage (from the repository root):
    python -m model.train --private-dir <dir> [--out <file.joblib>]
"""
from __future__ import annotations

import argparse
import hashlib
import os
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .augment import make_synthetic
from .data import load_sessions, subset_pools
from .features import FEATURE_ORDER, compute_medians, raw_vector, vectorize
from .predict import threadpool_one
from .rule_interface import load_rule
from .settings import load_settings

HGB_PARAMS = dict(random_state=0, early_stopping=False, max_iter=300, learning_rate=0.1, max_leaf_nodes=31)
SEED = 0   # seed of the synthetic rows of the frozen model


def fit_hgb(X: np.ndarray, y: Sequence[str]):
    from sklearn.ensemble import HistGradientBoostingClassifier
    clf = HistGradientBoostingClassifier(**HGB_PARAMS)
    with threadpool_one():
        clf.fit(X, np.asarray(y, dtype=object))
    return clf


def build_training_set(data: Dict[str, Any], train_rows: Sequence[Dict[str, Any]], drop_ids: set, n_synthetic: int,
                       seed: int, rule) -> Tuple[np.ndarray, List[str], Dict[str, float], Dict[str, Any]]:
    """Augmented training set -> (X, y, medians, augmentation stats).

    Synthetic rows are made from the pools in `data` (material, ages, surveys) without the participants in drop_ids,
    and are followed by the real rows train_rows. The frozen model uses the training-set pools and drop_ids = {};
    each cross-validation fold uses the pools of all participants and drops the participants of its test fold.
    """
    material, ages, surveys = subset_pools(data, drop_ids)
    syn = make_synthetic(material, ages, surveys, n_synthetic, seed, rule)
    raws = syn["raws"] + [raw_vector(r["features"], r["meta"]) for r in train_rows]
    y = syn["classes"] + [r["rule_class"] for r in train_rows]
    med = compute_medians(raws)
    X = vectorize(raws, med)
    return X, y, med, syn["stats"]


def sha256_array(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def train_final_model(settings: Dict[str, Any], n_synthetic: Optional[int] = None) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    import sklearn
    rule = load_rule(settings["rule_module"])
    data = load_sessions(settings, rule)
    n = int(n_synthetic if n_synthetic is not None else settings["n_synthetic_rows"])
    X, y, med, stats = build_training_set(data, data["train_real"], set(), n, SEED, rule)
    clf = fit_hgb(X, y)
    bundle = {"model": clf, "medians": med, "feature_order": list(FEATURE_ORDER),
              "classes": [str(c) for c in clf.classes_], "sklearn_version": sklearn.__version__,
              "train_info": {"seed": SEED, "hgb_params": HGB_PARAMS, "X_sha256": sha256_array(X),
                             "y_sha256": sha256_text("\n".join(y))}}
    return bundle, {"counts": data["counts"], "n_removed_by_cap": stats["n_removed_by_cap"]}


def main(argv: Optional[List[str]] = None) -> int:
    import joblib
    ap = argparse.ArgumentParser(prog="python -m model.train",
                                 description="Train the frozen AI model on the augmented training set.")
    ap.add_argument("--private-dir", help="directory with settings.json (default: $TCVNS_PRIVATE_DIR)")
    ap.add_argument("--out", help="output file (default: <output_dir>/model.joblib); keep it private")
    ap.add_argument("--n-synthetic-rows", type=int, help="override for quick tests (default: private settings)")
    a = ap.parse_args(argv)
    settings = load_settings(a.private_dir)
    bundle, info = train_final_model(settings, a.n_synthetic_rows)
    out = a.out or os.path.join(settings["output_dir"], "model.joblib")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    joblib.dump(bundle, out)
    h = hashlib.sha256()
    with open(out, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    c = info["counts"]
    print(f"real training rows: {c['n_train_real']} recordings from {c['n_train_real_participants']} participants")
    print(f"synthetic candidates removed by the near-boundary cap: {info['n_removed_by_cap']}")
    print(f"training data sha256: X {bundle['train_info']['X_sha256'][:16]}  y {bundle['train_info']['y_sha256'][:16]}")
    print(f"saved file sha256 (this run): {h.hexdigest()[:16]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
