# -*- coding: utf-8 -*-
"""Recordings, the participant-level split and the pools used for data augmentation.

load_sessions() reads the feature table and the metadata (paths in the private settings), runs the rule on every
recording and returns (all lists keep feature-table order):

  sessions    every recording, duplicate files removed
  test_set    every recording of the test-set participants. Their recordings are listed in the private settings:
              the code applies the participant-level split but does not generate it (see README).
  train_real  training-set recordings with all required inputs and a rule class: the real training rows
  material    training-set recordings with valid physiology (valid ECG, the EEG band ratios and a hypnogram): the
              recordings from which synthetic rows are made
  ages        training-set participant -> recorded ages
  surveys     training-set participant -> recorded (ISI, PSQI) pairs with both scores present
  counts      aggregate counts (no identifiers)

Each recording is a dict with key, id (pseudonymised participant), features, meta, test_set, missing_inputs,
rule (the rule's result) and rule_class (T1-T5, or None when the rule returns no class).
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np

from .features import SIGNAL_REASONS, missing_input_reasons, normalize_meta, prepare_inputs


def _py(v: Any) -> Any:
    """numpy scalar -> Python scalar; NaN -> None."""
    if v is None:
        return None
    if isinstance(v, np.generic):
        v = v.item()
    if isinstance(v, float) and math.isnan(v):
        return None
    return v


def read_csv_rows(path: str) -> List[Dict[str, Any]]:
    import pandas as pd
    try:
        df = pd.read_csv(path, encoding="utf-8-sig", dtype={"session_id": str})
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as e:
        raise RuntimeError("csv_read_failed:" + type(e).__name__) from None
    df = df.astype(object)
    return [{k: _py(v) for k, v in rec.items()} for rec in df.to_dict("records")]


def session_key(r: Dict[str, Any]) -> str:
    return f"{r.get('id') or r.get('ID')}__{r.get('session_id')}"


def read_keys(path: str) -> List[str]:
    with open(path, encoding="utf-8-sig") as f:
        return [ln.strip() for ln in f if ln.strip()]


def load_sessions(settings: Dict[str, Any], rule) -> Dict[str, Any]:
    feats = read_csv_rows(settings["features_csv"])
    metas = {session_key(m): m for m in read_csv_rows(settings["meta_csv"])}
    test_keys = set(read_keys(settings["test_participant_keys"]))
    test_ids = {k.split("__")[0] for k in test_keys}
    duplicates = set(settings["duplicate_session_keys"])
    sessions, train_real, material, test_set = [], [], [], []
    reason_counts: Dict[str, int] = {}
    n_dup = 0
    for fr in feats:
        k = session_key(fr)
        if k in duplicates:
            n_dup += 1
            continue
        pid = fr.get("id") or fr.get("ID")
        m = metas.get(k, {})
        res = rule.label(fr, normalize_meta(m))
        reasons = missing_input_reasons(fr, m)
        is_test = (k in test_keys) or (pid in test_ids)
        s = {"key": k, "id": pid, "features": fr, "meta": m, "test_set": is_test, "missing_inputs": reasons,
             "rule": res, "rule_class": res["class"]}
        sessions.append(s)
        if is_test:
            test_set.append(s)
            continue
        if not any(r in SIGNAL_REASONS for r in reasons):
            material.append(s)
        if reasons:
            for r in reasons:
                reason_counts[r] = reason_counts.get(r, 0) + 1
            continue
        if res["class"] is None:
            reason_counts["rule_no_class"] = reason_counts.get("rule_no_class", 0) + 1
            continue
        train_real.append(s)
    ages: Dict[str, List[int]] = {}
    surveys: Dict[str, List[Tuple[float, float]]] = {}
    for s in sessions:
        if s["test_set"]:
            continue
        flat = prepare_inputs(s["features"], normalize_meta(s["meta"]))
        if flat.get("age") is not None:
            ages.setdefault(s["id"], []).append(int(round(flat["age"])))
        if flat.get("isi") is not None and flat.get("psqi") is not None:
            surveys.setdefault(s["id"], []).append((float(flat["isi"]), float(flat["psqi"])))
    all_keys = {session_key(fr) for fr in feats}
    counts = {"n_feature_rows": len(feats), "n_duplicate_files_dropped": n_dup,
              "n_test_keys_not_in_feature_table": len(test_keys - all_keys), "n_sessions": len(sessions),
              "n_participants": len({s["id"] for s in sessions}),
              "n_test_sessions": len(test_set), "n_test_participants": len({s["id"] for s in test_set}),
              "n_training_set_sessions": len(sessions) - len(test_set),
              "n_training_set_participants": len({s["id"] for s in sessions if not s["test_set"]}),
              "training_set_exclusions": dict(sorted(reason_counts.items())),
              "n_train_real": len(train_real), "n_train_real_participants": len({s["id"] for s in train_real}),
              "n_material_sessions": len(material), "n_material_participants": len({s["id"] for s in material}),
              "n_age_participants": len(ages), "n_survey_participants": len(surveys)}
    return {"sessions": sessions, "train_real": train_real, "material": material, "test_set": test_set,
            "ages": ages, "surveys": surveys, "counts": counts}


def subset_pools(data: Dict[str, Any], drop_ids: set) -> Tuple[list, dict, dict]:
    """Material, age and questionnaire pools without the given participants."""
    material = [s for s in data["material"] if s["id"] not in drop_ids]
    ages = {k: v for k, v in data["ages"].items() if k not in drop_ids}
    surveys = {k: v for k, v in data["surveys"].items() if k not in drop_ids}
    return material, ages, surveys


def main(argv=None) -> int:
    """Print the aggregate counts of the data split (no identifiers)."""
    import argparse
    import json

    from .rule_interface import load_rule
    from .settings import load_settings
    ap = argparse.ArgumentParser(prog="python -m model.data",
                                 description="Counts of recordings and participants in the data split.")
    ap.add_argument("--private-dir", help="directory with settings.json (default: $TCVNS_PRIVATE_DIR)")
    a = ap.parse_args(argv)
    settings = load_settings(a.private_dir)
    data = load_sessions(settings, load_rule(settings["rule_module"]))
    print(json.dumps(data["counts"], indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
