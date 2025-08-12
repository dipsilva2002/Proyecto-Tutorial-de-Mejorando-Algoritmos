from __future__ import annotations
import os
from pathlib import Path
import warnings
warnings.filterwarnings("ignore")
import pandas as pd
import numpy as np
from joblib import dump
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, HistGradientBoostingClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score
from utils import (
    get_splits_from_source,
    evaluate_classifier, save_json,
    MODELS_DIR, FIG_DIR, plot_acc_curve
)

HAS_XGB = True
try:
    from xgboost import XGBClassifier
except Exception:
    HAS_XGB = False

RANDOM_STATE = 42
N_JOBS = os.cpu_count() or 2

def tune_n_estimators(model_ctor, X, y, est_values, label):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    for n in est_values:
        model = model_ctor(n)
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=N_JOBS)
        results.append((n, scores.mean()))
    plot_acc_curve(results, f"{label}: CV Accuracy vs n_estimators", FIG_DIR / f"{label}_cv_acc_vs_n.png")
    return results

def main():
    X_train, X_test, y_train, y_test = get_splits_from_source()

    tree = DecisionTreeClassifier(random_state=RANDOM_STATE, class_weight="balanced")
    rf = RandomForestClassifier(
        n_estimators=300, max_depth=None, random_state=RANDOM_STATE, n_jobs=N_JOBS, class_weight="balanced_subsample"
    )
    tree.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    metrics = {}
    metrics["decision_tree"] = evaluate_classifier(tree, X_test, y_test, label="decision_tree")
    metrics["random_forest"] = evaluate_classifier(rf, X_test, y_test, label="random_forest")

    gbc = GradientBoostingClassifier(
        n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RANDOM_STATE
    )
    gbc.fit(X_train, y_train)
    metrics["gradient_boosting"] = evaluate_classifier(gbc, X_test, y_test, label="gradient_boosting")

    hgb = HistGradientBoostingClassifier(
        max_depth=None, learning_rate=0.06, max_iter=300, random_state=RANDOM_STATE
    )
    hgb.fit(X_train, y_train)
    metrics["hist_gradient_boosting"] = evaluate_classifier(hgb, X_test, y_test, label="hist_gradient_boosting")

    if HAS_XGB:
        xgb = XGBClassifier(
            n_estimators=400, max_depth=4, learning_rate=0.05,
            subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
            eval_metric="logloss", random_state=RANDOM_STATE,
            n_jobs=N_JOBS, tree_method="hist"
        )
        xgb.fit(X_train, y_train)
        metrics["xgboost"] = evaluate_classifier(xgb, X_test, y_test, label="xgboost")

    est_grid = [50, 100, 150, 200, 300, 400, 600]
    def gbc_ctor(n):
        return GradientBoostingClassifier(
            n_estimators=n, learning_rate=0.05, max_depth=3, subsample=0.9, random_state=RANDOM_STATE
        )
    _ = tune_n_estimators(gbc_ctor, X_train, y_train, est_grid, label="GradientBoosting")

    if HAS_XGB:
        def xgb_ctor(n):
            return XGBClassifier(
                n_estimators=n, max_depth=4, learning_rate=0.05,
                subsample=0.9, colsample_bytree=0.8, reg_lambda=1.0,
                eval_metric="logloss", random_state=RANDOM_STATE,
                n_jobs=N_JOBS, tree_method="hist"
            )
        _ = tune_n_estimators(xgb_ctor, X_train, y_train, est_grid, label="XGBoost")

    dump(tree, MODELS_DIR / "decision_tree.joblib")
    dump(rf, MODELS_DIR / "random_forest.joblib")
    dump(gbc, MODELS_DIR / "gradient_boosting.joblib")
    dump(hgb, MODELS_DIR / "hist_gradient_boosting.joblib")
    if HAS_XGB:
        dump(xgb, MODELS_DIR / "xgboost.joblib")

    save_json(metrics, MODELS_DIR / "metrics_boosting_vs_tree_rf.json")

    best_name = max(metrics.keys(), key=lambda k: metrics[k]["accuracy"] or -1)
    print("\n=== ACCURACIES ===")
    for k, v in metrics.items():
        roc = v['roc_auc'] if v['roc_auc'] is not None else 'n/a'
        print(f"{k:25s} -> acc: {v['accuracy']:.4f}  roc_auc: {roc}")
    print(f"\nMe quedo con: {best_name} (por accuracy en test).")

    best = metrics[best_name]
    rep_df = pd.DataFrame(best["report"]).T
    cls_rows = rep_df.index[rep_df.index.isin(["0", "1"])]
    if cls_rows.empty:
        cls_rows = rep_df.index[rep_df.index.str.isnumeric()]
    if not cls_rows.empty:
        best_cls = rep_df.loc[cls_rows, "precision"].idxmax()
        worst_cls = rep_df.loc[cls_rows, "precision"].idxmin()
        print(f"Mejor clase por precision: {best_cls}  |  Peor clase: {worst_cls}")

    print("Revisa 'models/metrics_boosting_vs_tree_rf.json' y las gráficas en 'reports/figures/'.\n")

if __name__ == "__main__":
    main()
