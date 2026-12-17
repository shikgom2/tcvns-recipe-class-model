# -*- coding: utf-8 -*-
"""Class probabilities and the model's class (the most probable class)."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

from .features import CLASSES, raw_vector, vectorize


def threadpool_one():
    """Single-threaded native code, so that training and prediction are deterministic."""
    from threadpoolctl import threadpool_limits
    return threadpool_limits(limits=1, user_api="openmp")


def load_model(path: str) -> Dict[str, Any]:
    """A saved model bundle: model, medians, feature_order, classes, ..."""
    import joblib
    return joblib.load(path)


def proba_full(clf, X: np.ndarray) -> np.ndarray:
    """(n, 5) probabilities in CLASSES order (0.0 for a class the model never saw)."""
    with threadpool_one():
        p = clf.predict_proba(X)
    out = np.zeros((X.shape[0], len(CLASSES)), dtype=np.float64)
    for j, c in enumerate(clf.classes_):
        out[:, CLASSES.index(str(c))] = p[:, j]
    return out


def predict_classes(clf, X: np.ndarray) -> List[str]:
    p = proba_full(clf, X)
    return [CLASSES[int(i)] for i in np.argmax(p, axis=1)]


def predict(features: Dict[str, Any], meta: Optional[Dict[str, Any]], bundle: Dict[str, Any]) -> Dict[str, Any]:
    """One recording -> {'class': most probable class, 'proba': {class: probability}}."""
    X = vectorize([raw_vector(features, meta)], bundle["medians"], bundle["feature_order"])
    p = proba_full(bundle["model"], X)[0]
    return {"class": CLASSES[int(np.argmax(p))], "proba": {c: float(p[i]) for i, c in enumerate(CLASSES)}}
