# -*- coding: utf-8 -*-
"""Agreement of the frozen model with the rule in the test set.

primary            test-set recordings with all required inputs of sufficient quality and a rule class
all_rule_labelled  every test-set recording with a rule class, including recordings without all required inputs
In both sets, missing values are replaced by the frozen model's medians before prediction.

95 % CIs: percentile intervals of a participant-clustered bootstrap (B = 10,000). The two sets are evaluated in this
order (all_rule_labelled, then primary) from one random stream with seed BOOT_SEED.

Usage (from the repository root):
    python -m evaluation.test_set --private-dir <dir> [--model <file.joblib>]
The model defaults to 'frozen_model' in the private settings. Writes aggregates only (no identifiers).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import List, Optional

import numpy as np

from evaluation.metrics import agreement, participant_bootstrap_ci
from model.data import load_sessions
from model.features import raw_vector, vectorize
from model.predict import load_model, predict_classes
from model.rule_interface import load_rule
from model.settings import load_settings

B = 10000
BOOT_SEED = 20261119


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m evaluation.test_set",
                                 description="Agreement of the frozen model with the rule in the test set.")
    ap.add_argument("--private-dir", help="directory with settings.json (default: $TCVNS_PRIVATE_DIR)")
    ap.add_argument("--model", help="model file (default: 'frozen_model' in the private settings)")
    ap.add_argument("--out", help="output JSON (default: <output_dir>/test_set.json)")
    a = ap.parse_args(argv)
    settings = load_settings(a.private_dir)
    model_path = a.model or settings.get("frozen_model")
    if not model_path:
        raise SystemExit("No model: pass --model or set 'frozen_model' in the private settings.")
    rule = load_rule(settings["rule_module"])
    data = load_sessions(settings, rule)
    bundle = load_model(model_path)

    labelled = [s for s in data["test_set"] if s["rule_class"] is not None]
    primary = [s for s in labelled if not s["missing_inputs"]]
    rng = np.random.default_rng(BOOT_SEED)
    out = {"n_test_sessions": data["counts"]["n_test_sessions"],
           "n_test_participants": data["counts"]["n_test_participants"],
           "bootstrap": {"B": B, "seed": BOOT_SEED, "unit": "participant"}}
    for name, rows in (("all_rule_labelled", labelled), ("primary", primary)):   # order fixes the random stream
        X = vectorize([raw_vector(r["features"], r["meta"]) for r in rows], bundle["medians"], bundle["feature_order"])
        pred = predict_classes(bundle["model"], X)
        ag = agreement([r["rule_class"] for r in rows], pred)
        ci95, k = participant_bootstrap_ci(rows, pred, rng, B)
        ag.update({"n_participants": k, "rate_ci95": ci95})
        out[name] = ag
        print(f"{name}: {ag['agree']}/{ag['n']} = {100 * ag['rate']:.1f}% "
              f"(95% CI {100 * ci95[0]:.1f}-{100 * ci95[1]:.1f}%; {k} participants)")
    path = a.out or os.path.join(settings["output_dir"], "test_set.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
