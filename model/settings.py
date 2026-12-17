# -*- coding: utf-8 -*-
"""Private settings, kept outside this repository.

Everything that is withheld or that identifies recordings is read from a private directory outside the repository:
the paths of the data files, the decision-rule module, the list of the test-set participants, the duplicate
recording files to drop, the number of synthetic rows and the path of the frozen model. The directory is
given with --private-dir or the environment variable TCVNS_PRIVATE_DIR and must contain settings.json; see
config/private_settings.example.json for the keys. Relative paths in settings.json are relative to the private
directory.
"""
from __future__ import annotations

import json
import os
from typing import Any, Dict, Optional

ENV_VAR = "TCVNS_PRIVATE_DIR"
REQUIRED = ("features_csv", "meta_csv", "test_participant_keys", "duplicate_session_keys", "rule_module",
            "n_synthetic_rows")
PATH_KEYS = ("features_csv", "meta_csv", "test_participant_keys", "rule_module", "frozen_model", "output_dir")


def load_settings(private_dir: Optional[str] = None) -> Dict[str, Any]:
    d = private_dir or os.environ.get(ENV_VAR)
    if not d:
        raise SystemExit(f"Private settings not found: pass --private-dir or set {ENV_VAR}.")
    d = os.path.abspath(d)
    path = os.path.join(d, "settings.json")
    if not os.path.isfile(path):
        raise SystemExit("settings.json not found in the private directory.")
    with open(path, encoding="utf-8-sig") as f:
        s = json.load(f)
    missing = [k for k in REQUIRED if s.get(k) is None]
    if missing:
        raise SystemExit("settings.json lacks: " + ", ".join(missing))
    if not s.get("output_dir"):
        s["output_dir"] = "outputs"
    for k in PATH_KEYS:
        if s.get(k):
            s[k] = os.path.normpath(os.path.join(d, s[k]))
    s["n_synthetic_rows"] = int(s["n_synthetic_rows"])
    dup = s["duplicate_session_keys"]
    if isinstance(dup, str):
        dup = [dup]
    s["duplicate_session_keys"] = list(dup)
    s["private_dir"] = d
    return s
