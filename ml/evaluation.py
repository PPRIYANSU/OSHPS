"""Leak-free model comparison, evaluation and persistence shared by both training scripts."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5


def candidate_models():
    """Two simple, well-understood algorithms to compare."""
    return {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=3,
                                                random_state=RANDOM_STATE, n_jobs=1),
    }


def _test_metrics(pipe, X_test, y_test):
    pred = pipe.predict(X_test)
    score = pipe.predict_proba(X_test)[:, 1]
    tn, fp, fn, tp = confusion_matrix(y_test, pred, labels=[0, 1]).ravel()
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test, score)),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def train_and_save(df, module, build_pipeline, target, out_dir, dataset_info):
    """Split -> cross-validate candidates on TRAIN only -> pick best -> evaluate on TEST -> save.

    Selection uses cross-validated ROC-AUC on the training split; the held-out
    test split is only used to report metrics, never to choose the model.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    X, y = df[module.feature_names], df[target]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results = {}
    for name, est in candidate_models().items():
        pipe = build_pipeline(est)
        cvres = cross_validate(pipe, X_train, y_train, cv=cv,
                               scoring=["roc_auc", "f1", "accuracy"])
        pipe.fit(X_train, y_train)
        results[name] = {
            "cv_roc_auc_mean": float(np.mean(cvres["test_roc_auc"])),
            "cv_roc_auc_std": float(np.std(cvres["test_roc_auc"])),
            "cv_f1_mean": float(np.mean(cvres["test_f1"])),
            "cv_accuracy_mean": float(np.mean(cvres["test_accuracy"])),
            "test": _test_metrics(pipe, X_test, y_test),
            "_pipeline": pipe,
        }

    best = max(results, key=lambda n: results[n]["cv_roc_auc_mean"])
    final_pipe = results[best]["_pipeline"]
    bundle = {
        "pipeline": final_pipe,
        "feature_order": module.feature_names,
        "model_name": best,
        "feature_ranges": {c: [float(X_train[c].min()), float(X_train[c].max())]
                           for c in X_train.columns},
        "metrics": {n: {k: v for k, v in r.items() if k != "_pipeline"} for n, r in results.items()},
        "selected_model": best,
        "selection_rule": f"highest mean {CV_FOLDS}-fold cross-validated ROC-AUC on the training split",
        "split": {"test_size": TEST_SIZE, "random_state": RANDOM_STATE,
                  "n_total": int(len(df)), "n_train": int(len(X_train)), "n_test": int(len(X_test)),
                  "positive_rate": float(y.mean())},
        "dataset": dataset_info,
        "trained_at": datetime.now().isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    joblib.dump(bundle, out_dir / f"{module.key}_model.pkl")
    meta = {k: v for k, v in bundle.items() if k != "pipeline"}
    (out_dir / f"{module.key}_metrics.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return bundle
