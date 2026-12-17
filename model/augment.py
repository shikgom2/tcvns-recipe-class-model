# -*- coding: utf-8 -*-
"""Data augmentation: synthetic training rows.

Each synthetic row starts from a recording with valid physiology in the source pool: the training set for the frozen
model, and all participants outside the test fold in the extended cross-validation (a participant is drawn first,
then one of that participant's recordings, both uniformly at random). Its ten physiological values
(baseline RMSSD and mean NN, the four EEG band ratios, SE, N3/TST, WASO/TIB and REM/TST) are varied by Gaussian
noise with SD = JITTER_IQR_FACTOR x the inter-quartile range of that value over the source recordings, and clipped
to a plausible range (CLIP); REM/TST = 0 (no REM sleep scored) stays 0. All six EEG band ratios are then rescaled so
that their sum is unchanged. An age (half drawn uniformly from SYNTH_AGE_RANGE, half from the recorded ages,
participant first), a sex (female or male with equal probability) and questionnaire scores (a recorded (ISI, PSQI)
pair, participant first; ISI removed in 20 % of rows and PSQI in another 20 %) complete the row, independently of
the source recording.

The rule labels every row; rows for which it returns no class are discarded. Rows away from the rule's class
boundaries are capped at a share of 1 - NEAR_TARGET_FRAC, so that at least NEAR_TARGET_FRAC of the rows lie near a
boundary (as decided by rule.near_boundary(), which is withheld with the rule module); candidates are otherwise
accepted in the order they are generated. The number of rows is set in the private settings.
"""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .features import NNI_RANGE_MS, none_if_nan, raw_vector

JITTER_FEATURES = ("rmssd_base", "nni_base", "psd_delta", "psd_alpha", "psd_beta", "psd_gamma", "se", "n3_of_tst",
                   "waso_of_tib", "rem_of_tst")
CLIP = {"rmssd_base": (5.0, 200.0), "nni_base": NNI_RANGE_MS, "se": (1.0, 100.0), "n3_of_tst": (0.0, 100.0),
        "psd_delta": (0.0, 100.0), "psd_alpha": (0.0, 100.0), "psd_beta": (0.0, 100.0), "psd_gamma": (0.0, 100.0),
        "waso_of_tib": (0.0, 1.0), "rem_of_tst": (0.5, 100.0)}
BANDS = ("psd_delta", "psd_theta", "psd_alpha", "psd_sigma", "psd_beta", "psd_gamma")
JITTER_IQR_FACTOR = 0.1
SYNTH_AGE_RANGE = (19, 85)
SURVEY_MISSING_FRAC = 0.2      # ISI only missing in 20 % of rows, PSQI only missing in 20 %, never both
NEAR_TARGET_FRAC = 0.5


def _iqr(vals: List[float]) -> float:
    a = np.asarray(vals, dtype=float)
    return float(np.percentile(a, 75) - np.percentile(a, 25)) if a.size else 0.0


def _material_values(fr: Dict[str, Any]) -> Dict[str, Optional[float]]:
    """The ten values that are varied (sleep-architecture values only when sleep was scored)."""
    tst = none_if_nan(fr.get("tst"))
    sleep = tst is not None and tst > 0
    waso, tib = none_if_nan(fr.get("waso")), none_if_nan(fr.get("tib"))
    out = {k: none_if_nan(fr.get(k)) for k in ("rmssd_base", "nni_base", "psd_delta", "psd_alpha", "psd_beta",
                                               "psd_gamma")}
    out["se"] = none_if_nan(fr.get("se")) if sleep else None
    out["n3_of_tst"] = none_if_nan(fr.get("n3_of_tst")) if sleep else None
    out["waso_of_tib"] = (waso / tib) if (sleep and waso is not None and tib is not None and tib > 0) else None
    out["rem_of_tst"] = none_if_nan(fr.get("rem_of_tst")) if sleep else None
    return out


def jitter_iqr(material: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    """Inter-quartile range of each varied value over the source recordings (REM/TST: positive values only)."""
    vals: Dict[str, List[float]] = {k: [] for k in JITTER_FEATURES}
    for s in material:
        mv = _material_values(s["features"])
        for k in JITTER_FEATURES:
            v = mv[k]
            if v is None:
                continue
            if k == "rem_of_tst" and v <= 0:
                continue
            vals[k].append(v)
    return {k: _iqr(v) for k, v in vals.items()}


def _by_person(rows: Sequence[Any], key_fn) -> Tuple[List[str], Dict[str, List[Any]]]:
    d: Dict[str, List[Any]] = {}
    for r in rows:
        d.setdefault(key_fn(r), []).append(r)
    ids = sorted(d)
    return ids, d


def make_synthetic(material: Sequence[Dict[str, Any]], ages: Dict[str, List[int]],
                   surveys: Dict[str, List[Tuple[float, float]]], n: int, seed: int, rule) -> Dict[str, Any]:
    """n synthetic rows labelled by the rule.

    Returns raws (the 14 features of each row), classes, near (bool per row) and stats (aggregates, including
    n_removed_by_cap: candidates rejected because the rows away from the class boundaries had filled their share).
    """
    rng = np.random.default_rng(seed)
    pids, by_pid = _by_person(material, lambda s: s["id"])
    for p in pids:
        by_pid[p] = sorted(by_pid[p], key=lambda s: s["key"])
    age_ids = sorted(ages)
    surv_ids = sorted(surveys)
    iqr = jitter_iqr(material)
    n_far_max = n - int(round(n * NEAR_TARGET_FRAC))   # cap on rows away from the class boundaries
    n_far = 0
    raws, classes, nears = [], [], []
    n_cand = n_cand_near = n_dropped = n_capped = 0
    while len(raws) < n:
        m = max(2000, int((n - len(raws)) * 2.5))
        u_p = rng.random(m)
        u_s = rng.random(m)
        jit = {k: rng.normal(0.0, 1.0, m) for k in JITTER_FEATURES}
        age_uniform = rng.integers(SYNTH_AGE_RANGE[0], SYNTH_AGE_RANGE[1] + 1, m)
        u_ap, u_as = rng.random(m), rng.random(m)
        age_pick = rng.random(m) < 0.5
        sex_pick = rng.random(m) < 0.5
        u_qp, u_qs = rng.random(m), rng.random(m)
        u_miss = rng.random(m)
        for i in range(m):
            if len(raws) >= n:
                break
            pid = pids[int(u_p[i] * len(pids))]
            src_s = by_pid[pid][int(u_s[i] * len(by_pid[pid]))]
            src = src_s["features"]
            mv = _material_values(src)
            fr = dict(src)
            new: Dict[str, Optional[float]] = {}
            for k in JITTER_FEATURES:
                v = mv[k]
                if v is None:
                    new[k] = None
                    continue
                if k == "rem_of_tst" and v <= 0:
                    new[k] = 0.0
                    continue
                v = v + float(jit[k][i]) * iqr[k] * JITTER_IQR_FACTOR
                lo, hi = CLIP[k]
                new[k] = min(hi, max(lo, v))
            for k in ("rmssd_base", "nni_base", "psd_delta", "psd_alpha", "psd_beta", "psd_gamma", "se", "n3_of_tst",
                      "rem_of_tst"):
                if new[k] is not None:
                    fr[k] = new[k]
            if new["waso_of_tib"] is not None:
                fr["waso"] = new["waso_of_tib"] * float(none_if_nan(src.get("tib")))
            # keep the sum of the six band ratios (theta and sigma are not varied)
            if all(none_if_nan(src.get(b)) is not None for b in BANDS):
                s_old = sum(float(src[b]) for b in BANDS)
                s_new = sum(float(fr[b]) for b in BANDS)
                if s_new > 0 and s_old > 0:
                    for b in BANDS:
                        fr[b] = float(fr[b]) * s_old / s_new
            if age_pick[i]:
                age = int(age_uniform[i])
            else:
                ap = age_ids[int(u_ap[i] * len(age_ids))]
                age = int(ages[ap][int(u_as[i] * len(ages[ap]))])
            qp = surv_ids[int(u_qp[i] * len(surv_ids))]
            isi, psqi = surveys[qp][int(u_qs[i] * len(surveys[qp]))]
            if u_miss[i] < SURVEY_MISSING_FRAC:
                isi = None
            elif u_miss[i] < 2 * SURVEY_MISSING_FRAC:
                psqi = None
            meta = {"age": age, "sex": "F" if sex_pick[i] else "M", "isi": isi, "psqi": psqi, "q_status": "measured"}
            res = rule.label(fr, meta)
            if res["class"] is None:
                n_dropped += 1
                continue
            n_cand += 1
            nb = bool(rule.near_boundary(res))
            n_cand_near += int(nb)
            if not nb:
                if n_far >= n_far_max:
                    n_capped += 1
                    continue
                n_far += 1
            raws.append(raw_vector(fr, meta))
            classes.append(res["class"])
            nears.append(nb)
    stats = {"seed": seed, "n_dropped_no_class": n_dropped, "n_removed_by_cap": n_capped,
             "natural_near_frac": (n_cand_near / n_cand) if n_cand else None,
             "final_near_frac": (sum(nears) / len(nears)) if nears else None,
             "n_material_sessions": len(material), "n_material_participants": len(pids),
             "n_age_participants": len(age_ids), "n_survey_participants": len(surv_ids),
             "jitter_iqr": iqr}
    return {"raws": raws, "classes": classes, "near": nears, "stats": stats}
