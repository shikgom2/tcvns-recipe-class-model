# -*- coding: utf-8 -*-
"""Model inputs: the 14 features and 5 missing-value indicators of a recording.

A recording is one row of the feature table produced by the laboratory's processing pipeline (not included here)
together with its metadata (age, sex, ISI, PSQI and questionnaire status).

prepare_inputs()         input conventions: sleep-architecture values are missing when no sleep was scored (total
                         sleep time 0); questionnaire scores are used only when their status is 'measured' or
                         'unverified' (scores administered far from the recording date are not used); an age <= 0 is
                         missing; sex is normalised to 'F' / 'M'.
raw_vector()             the 14 features (None = missing).
vectorize()              the 19 model inputs: the 14 features, with missing values replaced by the medians of the
                         augmented training set (synthetic and real training rows), followed by 5 indicators marking
                         a missing ISI, PSQI, SE, N3/TST or REM/TST.
missing_input_reasons()  why a recording lacks some required input of sufficient quality (empty list = all required
                         inputs present). The decision software returns no class for such a recording, and model
                         building uses only recordings with all required inputs as real training rows. The decision
                         software also applies a further signal-quality check to a value that is not in the feature
                         table; that check is not applied here.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

CLASSES = ("T1", "T2", "T3", "T4", "T5")

# The 14 features (name here <- feature-table column):
#   log_rmssd    ln RMSSD of the baseline NN intervals (<- rmssd_base, ms)
#   nni          mean NN interval of the baseline (<- nni_base, ms)
#   psd_delta, psd_alpha, psd_beta, psd_gamma
#                EEG band dB-area ratios (%), whole recording
#   se           sleep efficiency (%)
#   n3_of_tst    N3 / total sleep time (%)
#   waso_of_tib  wake after sleep onset / time in bed (fraction; <- waso, tib)
#   rem_of_tst   REM / total sleep time (%)
#   age (years), sex_f (1 = female), isi (ISI, 0-28), psqi (PSQI, 0-21)   (<- metadata)
RAW_KEYS = ("log_rmssd", "nni", "psd_delta", "psd_alpha", "psd_beta", "psd_gamma", "se", "n3_of_tst",
            "waso_of_tib", "rem_of_tst", "age", "sex_f", "isi", "psqi")
# Missing-value indicators (1 = missing). WASO/TIB has no indicator of its own: it goes missing together with SE
# when no sleep was scored.
MISSING_FLAGS = {"isi_missing": "isi", "psqi_missing": "psqi", "se_missing": "se", "n3_missing": "n3_of_tst",
                 "rem_missing": "rem_of_tst"}
FEATURE_ORDER = ("log_rmssd", "nni", "psd_delta", "psd_alpha", "psd_beta", "psd_gamma", "se", "n3_of_tst",
                 "waso_of_tib", "rem_of_tst", "age", "sex_f", "isi", "psqi",
                 "isi_missing", "psqi_missing", "se_missing", "n3_missing", "rem_missing")

QSTATUS_ACCEPT = ("measured", "unverified")

# Required inputs (missing_input_reasons)
NNI_RANGE_MS = (500.0, 1500.0)   # plausible mean NN interval of the baseline
BASELINE_MIN = 7.5               # minutes of baseline
DURATION_MIN = 45.0              # minutes of recording
N_MARKERS = 5                    # event markers of a complete standard session
EEG_BAND_KEYS = ("psd_delta", "psd_alpha", "psd_beta", "psd_gamma")
# Reasons that concern the physiological signals. Only recordings with none of them (valid physiology) are used as
# sources of synthetic rows.
SIGNAL_REASONS = ("ecg_invalid", "eeg_bands_missing", "hypnogram_missing")


def none_if_nan(v: Any) -> Optional[float]:
    """Blank, NaN or None -> None; anything else -> float (None if it cannot be converted)."""
    if v is None:
        return None
    if isinstance(v, str):
        v = v.strip()
        if v == "" or v.lower() in ("nan", "none", "null", "na", "n/a"):
            return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) else f


def normalize_sex(v: Any) -> Optional[str]:
    """'F' or 'M' (English or Korean labels); anything else -> None."""
    if not isinstance(v, str):
        return None
    s = v.strip().upper()
    if s in ("F", "FEMALE", "여", "여성"):   # Korean labels for female
        return "F"
    if s in ("M", "MALE", "남", "남성"):     # Korean labels for male
        return "M"
    return None


def normalize_meta(meta: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """A missing questionnaire status counts as 'unverified' when an ISI or PSQI score is present."""
    m = dict(meta or {})
    qs = m.get("q_status")
    if qs is None or (isinstance(qs, str) and qs.strip() == "") or (isinstance(qs, float) and math.isnan(qs)):
        if none_if_nan(m.get("isi")) is not None or none_if_nan(m.get("psqi")) is not None:
            m["q_status"] = "unverified"
    return m


def prepare_inputs(features_row: Dict[str, Any], meta_row: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Feature-table row + metadata -> flat dict of the values used by the model (None = missing)."""
    meta_row = meta_row or {}
    age = none_if_nan(meta_row.get("age"))
    if age is not None and age <= 0:
        age = None
    sex = normalize_sex(meta_row.get("sex"))
    q_status = str(meta_row.get("q_status") or "").strip()
    isi = psqi = None
    if q_status in QSTATUS_ACCEPT:
        isi = none_if_nan(meta_row.get("isi"))
        psqi = none_if_nan(meta_row.get("psqi"))
    tst = none_if_nan(features_row.get("tst"))
    se = none_if_nan(features_row.get("se"))
    waso = none_if_nan(features_row.get("waso"))
    n3 = none_if_nan(features_row.get("n3_of_tst"))
    rem = none_if_nan(features_row.get("rem_of_tst"))
    if tst is not None and tst <= 0:          # no sleep scored: sleep-architecture values are missing
        se = waso = n3 = rem = None
    return {
        "age": age,
        "sex": sex,
        "isi": isi,
        "psqi": psqi,
        "rmssd": none_if_nan(features_row.get("rmssd_base")),
        "nni": none_if_nan(features_row.get("nni_base")),
        "se": se,
        "tib": none_if_nan(features_row.get("tib")),
        "waso": waso,
        "n3": n3,
        "rem": rem,
        "delta": none_if_nan(features_row.get("psd_delta")),
        "alpha": none_if_nan(features_row.get("psd_alpha")),
        "beta": none_if_nan(features_row.get("psd_beta")),
        "gamma": none_if_nan(features_row.get("psd_gamma")),
    }


def raw_vector(features: Dict[str, Any], meta: Optional[Dict[str, Any]]) -> Dict[str, Optional[float]]:
    """The 14 features of one recording (None = missing)."""
    flat = prepare_inputs(features, normalize_meta(meta))
    rmssd = flat.get("rmssd")
    log_rmssd = math.log(rmssd) if (rmssd is not None and rmssd > 0) else None
    sex = flat.get("sex")
    waso, tib = flat.get("waso"), flat.get("tib")
    waso_of_tib = (float(waso) / float(tib)) if (waso is not None and tib is not None and tib > 0) else None
    return {
        "log_rmssd": log_rmssd,
        "nni": flat.get("nni"),
        "psd_delta": flat.get("delta"),
        "psd_alpha": flat.get("alpha"),
        "psd_beta": flat.get("beta"),
        "psd_gamma": flat.get("gamma"),
        "se": flat.get("se"),
        "n3_of_tst": flat.get("n3"),
        "waso_of_tib": waso_of_tib,
        "rem_of_tst": flat.get("rem"),
        "age": flat.get("age"),
        "sex_f": (1.0 if sex == "F" else 0.0) if sex is not None else None,
        "isi": flat.get("isi"),
        "psqi": flat.get("psqi"),
    }


def compute_medians(raws: Sequence[Dict[str, Optional[float]]], keys: Sequence[str] = RAW_KEYS) -> Dict[str, float]:
    """Median of each feature over the rows where it is present (0.0 if it is never present)."""
    med: Dict[str, float] = {}
    for k in keys:
        vals = [r[k] for r in raws if r.get(k) is not None]
        med[k] = float(np.median(np.asarray(vals, dtype=float))) if vals else 0.0
    return med


def vectorize(raws: Sequence[Dict[str, Optional[float]]], medians: Dict[str, float],
              feature_order: Optional[Sequence[str]] = None) -> np.ndarray:
    """Rows of features -> (n, 19) float64 matrix: missing values -> medians; indicators 1 where missing."""
    order = list(feature_order) if feature_order is not None else list(FEATURE_ORDER)
    X = np.zeros((len(raws), len(order)), dtype=np.float64)
    for i, r in enumerate(raws):
        for j, name in enumerate(order):
            if name in MISSING_FLAGS:
                X[i, j] = 1.0 if r.get(MISSING_FLAGS[name]) is None else 0.0
            else:
                v = r.get(name)
                X[i, j] = float(medians[name]) if v is None else float(v)
    return X


def missing_input_reasons(features: Dict[str, Any], meta: Optional[Dict[str, Any]]) -> List[str]:
    """Reasons why a recording lacks some required input of sufficient quality ([] = all present).

    Required: valid ECG (baseline RMSSD > 0 and a plausible mean NN interval), the EEG band ratios, a hypnogram,
    a complete standard session (all event markers, baseline and recording long enough), a recorded age and at
    least one usable questionnaire score.
    """
    flat = prepare_inputs(features, normalize_meta(meta))
    out: List[str] = []
    rmssd, nni = flat.get("rmssd"), flat.get("nni")
    if rmssd is None or rmssd <= 0 or nni is None or not (NNI_RANGE_MS[0] <= nni <= NNI_RANGE_MS[1]):
        out.append("ecg_invalid")
    if any(none_if_nan(features.get(k)) is None for k in EEG_BAND_KEYS):
        out.append("eeg_bands_missing")
    ne = none_if_nan(features.get("n_epochs"))
    if ne is None or ne <= 0:
        out.append("hypnogram_missing")
    nm = none_if_nan(features.get("n_markers"))
    if nm is None or int(nm) != N_MARKERS:
        out.append("markers_incomplete")
    if flat.get("age") is None:
        out.append("age_missing")
    if flat.get("isi") is None and flat.get("psqi") is None:
        out.append("questionnaires_missing")
    bl = none_if_nan(features.get("baseline_minutes"))
    if bl is None or bl < BASELINE_MIN:
        out.append("baseline_short")
    du = none_if_nan(features.get("duration_min"))
    if du is None or du < DURATION_MIN:
        out.append("recording_short")
    return out
