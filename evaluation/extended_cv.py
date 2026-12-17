# -*- coding: utf-8 -*-
"""Extended participant-grouped cross-validation of the model-building procedure.

pool      every recording with a rule class (duplicate files removed), from all participants, the test-set
          participants included.
splits    class-stratified, participant-grouped 5-fold cross-validation (StratifiedGroupKFold, shuffled), repeated
          with split seeds 0, 1 and 2, so every recording is predicted three times.
per fold  everything is rebuilt without the test-fold participants, with the frozen model's settings and the same
          function (model.train.build_training_set): real training rows = training-fold recordings with all
          required inputs; synthetic rows regenerated from the recordings, ages and questionnaires of all other
          participants, including participants without a rule-labelled recording, who are in no fold
          (seed = 1000 + 100 x split seed + fold); imputation medians of that fold's augmented training set;
          HGB_PARAMS. No setting is re-tuned.
evaluated all pooled recordings of the test-fold participants (all_rule_labelled) and those with all required
          inputs (primary). 95 % CIs: participant-clustered bootstrap (B = 10,000; per-participant counts summed over
          the three split seeds); the two sets are evaluated in this order from one stream with seed BOOT_SEED.

Usage (from the repository root):
    python -m evaluation.extended_cv --private-dir <dir> [--workers 8]
Writes aggregates only (no identifiers).
"""
import os
import sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import warnings  # noqa: E402

import numpy as np  # noqa: E402

from evaluation.metrics import ci95  # noqa: E402
from model.data import load_sessions  # noqa: E402
from model.features import SIGNAL_REASONS, normalize_meta, prepare_inputs, raw_vector, vectorize  # noqa: E402
from model.predict import predict_classes  # noqa: E402
from model.rule_interface import load_rule  # noqa: E402
from model.settings import load_settings  # noqa: E402
from model.train import build_training_set, fit_hgb  # noqa: E402

SPLIT_SEEDS = (0, 1, 2)
N_SPLITS = 5
SEED_BASE = 1000
B = 10000
BOOT_SEED = 20261125


def build_universe(data):
    """Pools over all participants (test-set participants included)."""
    sessions = data["sessions"]
    pool = [s for s in sessions if s["rule_class"] is not None]
    material = [s for s in sessions if not any(r in SIGNAL_REASONS for r in s["missing_inputs"])]
    ages, surveys = {}, {}
    for s in sessions:
        flat = prepare_inputs(s["features"], normalize_meta(s["meta"]))
        if flat.get("age") is not None:
            ages.setdefault(s["id"], []).append(int(round(flat["age"])))
        if flat.get("isi") is not None and flat.get("psqi") is not None:
            surveys.setdefault(s["id"], []).append((float(flat["isi"]), float(flat["psqi"])))
    return {"pool": pool, "material": material, "ages": ages, "surveys": surveys}


def cv_splits(rows, split_seeds, n_splits):
    from sklearn.model_selection import StratifiedGroupKFold
    y = np.asarray([r["rule_class"] for r in rows], dtype=object)
    groups = np.asarray([r["id"] for r in rows], dtype=object)
    out = []
    for ss in split_seeds:
        skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=ss)
        for fi, (tr, te) in enumerate(skf.split(np.zeros(len(rows)), y, groups)):
            out.append((ss, fi, [int(i) for i in tr], [int(i) for i in te]))
    return out


def _fingerprint(rows):
    return hashlib.sha256("\n".join(r["key"] for r in rows).encode("utf-8")).hexdigest()


_G = {}


def _init_worker(private_dir):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    warnings.simplefilter("ignore")
    settings = load_settings(private_dir)
    rule = load_rule(settings["rule_module"])
    _G["rule"] = rule
    _G["U"] = build_universe(load_sessions(settings, rule))


def run_fold(args):
    ss, fi, tr, te, synth_seed, fp, n_synth = args
    U, rule = _G["U"], _G["rule"]
    labeled = U["pool"]
    assert _fingerprint(labeled) == fp, "pool order differs between processes"
    train_rows = [labeled[i] for i in tr if not labeled[i]["missing_inputs"]]
    test_ids = {labeled[i]["id"] for i in te}
    assert not (test_ids & {labeled[i]["id"] for i in tr})
    X, y, med, stats = build_training_set(U, train_rows, test_ids, n_synth, synth_seed, rule)
    Xte = vectorize([raw_vector(labeled[i]["features"], labeled[i]["meta"]) for i in te], med)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        clf = fit_hgb(X, y)
        pred = predict_classes(clf, Xte)
    return {"ss": ss, "fi": fi, "te": list(te), "pred": pred, "n_removed_by_cap": stats["n_removed_by_cap"]}


def evaluate(rows, oof, subset_mask, rng):
    """Pooled agreement over the three split seeds and its participant-clustered bootstrap CI."""
    idx = [i for i, m in enumerate(subset_mask) if m]
    pids = sorted({rows[i]["id"] for i in idx})
    pmap = {p: j for j, p in enumerate(pids)}
    P = len(pids)
    draw = rng.integers(0, P, size=(B, P))
    W = np.zeros((B, P), dtype=np.float64)
    np.add.at(W, (np.arange(B)[:, None], draw), 1.0)
    counts = np.zeros((P, 2), dtype=np.float64)   # per participant, summed over the split seeds: predictions, agreements
    for ss in SPLIT_SEEDS:
        for i in idx:
            p = oof[ss][i]
            assert p is not None
            j = pmap[rows[i]["id"]]
            counts[j, 0] += 1
            counts[j, 1] += float(p == rows[i]["rule_class"])
    n, agree = int(counts[:, 0].sum()), int(counts[:, 1].sum())
    boot = W @ counts
    return {"n_sessions": len(idx), "n_participants": P, "n_predictions": n, "agree": agree, "rate": agree / n,
            "rate_ci95": ci95(boot[:, 1] / boot[:, 0])}


def main():
    ap = argparse.ArgumentParser(prog="python -m evaluation.extended_cv",
                                 description="Extended participant-grouped cross-validation.")
    ap.add_argument("--private-dir", help="directory with settings.json (default: $TCVNS_PRIVATE_DIR)")
    ap.add_argument("--workers", type=int, default=8, help="parallel processes (the results do not depend on it)")
    ap.add_argument("--n-synthetic-rows", type=int, help="override for quick tests (default: private settings)")
    ap.add_argument("--out", help="output JSON (default: <output_dir>/extended_cv.json)")
    a = ap.parse_args()
    from concurrent.futures import ProcessPoolExecutor

    warnings.simplefilter("ignore")
    settings = load_settings(a.private_dir)
    n_synth = int(a.n_synthetic_rows if a.n_synthetic_rows is not None else settings["n_synthetic_rows"])
    rule = load_rule(settings["rule_module"])
    U = build_universe(load_sessions(settings, rule))
    pool = U["pool"]
    fp = _fingerprint(pool)
    splits = cv_splits(pool, SPLIT_SEEDS, N_SPLITS)
    for ss in SPLIT_SEEDS:   # every pooled recording is in exactly one test fold per split seed
        assert sorted(i for s_, fi, tr, te in splits if s_ == ss for i in te) == list(range(len(pool)))
    jobs = [(ss, fi, tr, te, SEED_BASE + 100 * ss + fi, fp, n_synth) for ss, fi, tr, te in splits]
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init_worker,
                             initargs=(settings["private_dir"],)) as ex:
        results = list(ex.map(run_fold, jobs))
    oof = {ss: [None] * len(pool) for ss in SPLIT_SEEDS}
    for r in results:
        for i, p in zip(r["te"], r["pred"]):
            assert oof[r["ss"]][i] is None
            oof[r["ss"]][i] = p
    rng = np.random.default_rng(BOOT_SEED)
    ev_all = evaluate(pool, oof, [True] * len(pool), rng)
    ev_pri = evaluate(pool, oof, [not s["missing_inputs"] for s in pool], rng)
    out = {"design": {"n_splits": N_SPLITS, "split_seeds": list(SPLIT_SEEDS), "synthetic_seed": "1000 + 100 x split seed + fold",
                      "bootstrap": {"B": B, "seed": BOOT_SEED, "unit": "participant"}},
           "all_rule_labelled": ev_all, "primary": ev_pri,
           "synthetic_candidates_removed_by_cap": int(sum(r["n_removed_by_cap"] for r in results))}
    for name, ev in (("primary", ev_pri), ("all_rule_labelled", ev_all)):
        lo, hi = ev["rate_ci95"]
        print(f"{name}: {ev['agree']}/{ev['n_predictions']} predictions = {100 * ev['rate']:.1f}% "
              f"(95% CI {100 * lo:.1f}-{100 * hi:.1f}%); "
              f"{ev['n_sessions']} recordings from {ev['n_participants']} participants, 3 repeats")
    path = a.out or os.path.join(settings["output_dir"], "extended_cv.json")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
