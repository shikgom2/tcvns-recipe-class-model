# -*- coding: utf-8 -*-
"""Interface to the decision rule, which is not part of this repository.

The rule labels every training row and gives the reference class for evaluation. It is the device manufacturer's
deterministic regimen-assignment rule: it computes an arousal index and a sleep-architecture deficit index and
assigns the class through an ordered cascade. Its weights, thresholds, regimen table and override rules are withheld
and are available on request, subject to the manufacturer's agreement.

Model building needs two calls, which a local module (path in the private settings, key "rule_module") provides:

    label(features_row, meta_row) -> dict
        Runs the rule on one recording: a row of the feature table and its metadata (age, sex, ISI, PSQI and
        questionnaire status). The result must contain "class": one of "T1" ... "T5", or None when the rule returns
        no class (it returns a class only for recordings with a recorded age and a baseline RMSSD and mean NN above
        zero). Other keys are opaque here and are passed back unchanged to near_boundary().

    near_boundary(result) -> bool
        Whether a labelled row lies near one of the rule's class boundaries. The definition was written by the model
        developers in terms of the rule's withheld internals and is withheld with the rule module. Used only for the
        cap on synthetic rows away from the boundaries (model/augment.py). The cap removed no row for the frozen
        model or in any cross-validation fold, so it had no effect on the results: a near_boundary() that always
        returns True, which turns the cap off, gives the same results.
"""
from __future__ import annotations

import importlib.util
import os
from types import ModuleType
from typing import Dict

_CACHE: Dict[str, ModuleType] = {}


def load_rule(path: str) -> ModuleType:
    path = os.path.abspath(path)
    if path not in _CACHE:
        spec = importlib.util.spec_from_file_location("decision_rule", path)
        if spec is None or spec.loader is None:
            raise SystemExit("The rule module could not be loaded (check 'rule_module' in the private settings).")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        for name in ("label", "near_boundary"):
            if not callable(getattr(mod, name, None)):
                raise SystemExit(f"The rule module must define {name}().")
        _CACHE[path] = mod
    return _CACHE[path]
