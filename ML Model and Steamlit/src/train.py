"""Retrain + tune every model WITHOUT perceived_productivity_score.

Usage (from the project root):
    python -m src.train              # full tuning
    python -m src.train --quick      # small search, for a smoke test

Writes to models/: best_model.joblib, meta.json, model_comparison.csv,
feature_importance.csv, test_predictions.csv
"""
from __future__ import annotations

import argparse
import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor, VotingRegressor)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline

from src.preprocess import (EXCLUDED_FEATURES, RAW_FEATURES, TARGET, build_preprocessor,
                            clean_frame, split_xy)

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
SEED = 42


def candidates(quick: bool):
    """name -> (estimator, param distributions). Optional libs are skipped if missing."""
    c = {
        "LinearRegression": (LinearRegression(), {}),
        "Ridge": (Ridge(), {"model__alpha": [0.1, 1, 3, 10, 30, 100]}),
        "KNN": (KNeighborsRegressor(), {"model__n_neighbors": [10, 15, 25, 40, 60],
                                        "model__weights": ["uniform", "distance"]}),
        "RandomForest": (RandomForestRegressor(random_state=SEED, n_jobs=-1), {
            "model__n_estimators": [200, 300], "model__max_depth": [8, 12, 16],
            "model__min_samples_leaf": [3, 5, 10], "model__max_features": [0.5, 0.8, 1.0]}),
        "GradientBoosting": (GradientBoostingRegressor(random_state=SEED), {
            "model__n_estimators": [150, 250, 400], "model__learning_rate": [0.03, 0.05, 0.08],
            "model__max_depth": [2, 3, 4], "model__subsample": [0.7, 0.85, 1.0],
            "model__min_samples_leaf": [10, 30, 60]}),
        "HistGradientBoosting": (HistGradientBoostingRegressor(random_state=SEED), {
            "model__learning_rate": [0.03, 0.05, 0.08], "model__max_iter": [200, 400, 600],
            "model__max_leaf_nodes": [8, 15, 31], "model__min_samples_leaf": [20, 50, 100],
            "model__l2_regularization": [0.0, 1.0, 5.0]}),
    }
    try:
        from xgboost import XGBRegressor
        c["XGBoost"] = (XGBRegressor(random_state=SEED, n_jobs=-1, tree_method="hist"), {
            "model__n_estimators": [200, 400, 600], "model__learning_rate": [0.02, 0.04, 0.08],
            "model__max_depth": [2, 3, 4], "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0], "model__min_child_weight": [3, 10, 30],
            "model__reg_lambda": [1, 5, 15]})
    except Exception:
        print("! xgboost not installed - skipped")
    try:
        from lightgbm import LGBMRegressor
        c["LightGBM"] = (LGBMRegressor(random_state=SEED, n_jobs=-1, verbose=-1), {
            "model__n_estimators": [200, 400, 600], "model__learning_rate": [0.02, 0.04, 0.08],
            "model__num_leaves": [8, 15, 31], "model__max_depth": [-1, 4, 6],
            "model__min_child_samples": [20, 50, 100], "model__subsample": [0.7, 0.85, 1.0],
            "model__colsample_bytree": [0.6, 0.8, 1.0], "model__reg_lambda": [0, 5, 15]})
    except Exception:
        print("! lightgbm not installed - skipped")
    return c


def metrics(y, p):
    return dict(r2=r2_score(y, p), rmse=float(np.sqrt(mean_squared_error(y, p))),
                mae=mean_absolute_error(y, p))


def main(quick: bool = False, n_iter: int = 25, cv: int = 5):
    if quick:
        n_iter, cv = 3, 3
    raw_path, clean_path = ROOT / "data" / "productivity_dataset.csv", ROOT / "data" / "cleaned.csv"
    df = clean_frame(pd.read_csv(raw_path if raw_path.exists() else clean_path))
    df.to_csv(clean_path, index=False)  # cleaned frame no longer carries perceived_productivity_score
    X, y = split_xy(df)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"Train {Xtr.shape} Test {Xte.shape}  | dropped inputs: {EXCLUDED_FEATURES}")

    rows, fitted = [], {}
    for name, (est, grid) in candidates(quick).items():
        t0 = time.time()
        pipe = Pipeline([("preprocess", build_preprocessor()), ("model", est)])
        if grid:
            n = min(n_iter, int(np.prod([len(v) for v in grid.values()])))
            search = RandomizedSearchCV(pipe, grid, n_iter=n, cv=cv, scoring="r2",
                                        n_jobs=-1, random_state=SEED, refit=True)
            search.fit(Xtr, ytr)
            best, cv_r2, params = search.best_estimator_, search.best_score_, search.best_params_
        else:
            best = pipe.fit(Xtr, ytr)
            cv_r2 = float(cross_val_score(pipe, Xtr, ytr, cv=cv, scoring="r2").mean())
            params = {}
        m = metrics(yte, best.predict(Xte))
        rows.append({**m, "model": name, "cv_r2": cv_r2, "best_params": str(params)})
        fitted[name] = best
        print(f"{name:22s} cv={cv_r2:.4f} test={m['r2']:.4f}  ({time.time()-t0:.0f}s)")

    # Ensemble of the 3 best tuned models (by CV R2)
    top = sorted(rows, key=lambda r: -r["cv_r2"])
    top3 = [r["model"] for r in top if r["model"] not in ("LinearRegression", "Ridge", "KNN")][:3]
    if len(top3) >= 2:
        vote = VotingRegressor([(n, clone(fitted[n])) for n in top3], n_jobs=1).fit(Xtr, ytr)
        cv_r2 = float(cross_val_score(VotingRegressor([(n, clone(fitted[n])) for n in top3]),
                                      Xtr, ytr, cv=3, scoring="r2").mean())
        m = metrics(yte, vote.predict(Xte))
        name = "Ensemble (" + "+".join(top3) + ")"
        rows.append({**m, "model": name, "cv_r2": cv_r2, "best_params": "voting average"})
        fitted[name] = vote
        print(f"{name:22s} cv={cv_r2:.4f} test={m['r2']:.4f}")

    res = pd.DataFrame(rows)
    # pick on CV score (not on the test set) so the test number stays an honest estimate
    best_name = res.sort_values("cv_r2", ascending=False).iloc[0]["model"]
    res = res.sort_values("cv_r2", ascending=False)
    best = fitted[best_name]
    pred = np.clip(best.predict(Xte), 3, 10)
    bm = metrics(yte, pred)

    out = ROOT / "models"
    out.mkdir(exist_ok=True)
    joblib.dump(best, out / "best_model.joblib")
    res.to_csv(out / "model_comparison.csv", index=False)
    pd.DataFrame({"actual": yte.values, "predicted": pred}).to_csv(out / "test_predictions.csv", index=False)

    Xs = Xte.sample(min(3000, len(Xte)), random_state=SEED)
    imp = permutation_importance(best, Xs, yte.loc[Xs.index], n_repeats=5,
                                 random_state=SEED, scoring="r2", n_jobs=1)
    pd.DataFrame({"feature": RAW_FEATURES, "importance": imp.importances_mean,
                  "std": imp.importances_std}).sort_values("importance", ascending=False)\
        .to_csv(out / "feature_importance.csv", index=False)

    (out / "meta.json").write_text(json.dumps({
        "best_model": best_name, "best_test_r2": bm["r2"], "best_test_rmse": bm["rmse"],
        "best_test_mae": bm["mae"], "n_train": len(Xtr), "n_test": len(Xte),
        "features": RAW_FEATURES, "excluded_features": EXCLUDED_FEATURES,
        "selected_by": "cross-validated R2",
    }, indent=2))
    print(f"\nBEST: {best_name}  test R2={bm['r2']:.4f} RMSE={bm['rmse']:.3f} MAE={bm['mae']:.3f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--n-iter", type=int, default=25)
    ap.add_argument("--cv", type=int, default=5)
    a = ap.parse_args()
    main(a.quick, a.n_iter, a.cv)
