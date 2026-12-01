"""Train, compare, tune and evaluate the Airbnb price model.

    python -m eurostay.ml.train            # full run (a few minutes)
    python -m eurostay.ml.train --quick    # fewer tuning rounds, for a fast check

Workflow (the order matters):
  1. Split off a TEST set (20%) and don't look at it until the very end.
  2. Show why a random split would cheat (leakage demo).
  3. Compare baseline / ridge / gradient boosting with grouped cross-validation
     on the TRAINING set only.
  4. Tune the best model's settings (hyperparameters), again with grouped CV.
  5. Train the final model on all training data; evaluate ONCE on the test set,
     overall and per city.
  6. Explain it: which features matter (permutation importance).
  7. Save the model + a metadata file + an experiment log entry + a report.
"""
from __future__ import annotations

import argparse
import json
import logging
import re
import time
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.inspection import permutation_importance
from sklearn.metrics import make_scorer
from sklearn.model_selection import (
    GroupKFold,
    GroupShuffleSplit,
    KFold,
    RandomizedSearchCV,
    cross_val_score,
)

from eurostay.analysis import charts, queries
from eurostay.analysis.run_eda import md_table
from eurostay.config import PROJECT_ROOT, settings
from eurostay.ml.features import CATEGORICAL, FEATURES, build_dataset
from eurostay.ml.models import BaselineMedian, euro_mae, make_gbm, make_ridge, price_metrics
from eurostay.tracking import log_run

log = logging.getLogger("eurostay.ml")

# Scorer for scikit-learn: it maximises scores, so the error is made negative.
EURO_MAE_SCORER = make_scorer(euro_mae, greater_is_better=False)

# A first run picked values at the edge of this grid (smallest leaves, most
# trees), so the grid was widened in that direction.
PARAM_SPACE = {
    "learning_rate": [0.03, 0.05, 0.1],
    "max_iter": [500, 800, 1200],
    "max_leaf_nodes": [31, 63, 127],
    "min_samples_leaf": [5, 10, 20, 50],
    "l2_regularization": [0.0, 0.1, 1.0],
}


def cv_mae(model, X, y, groups, cv) -> tuple[float, float]:
    scores = -cross_val_score(model, X, y, groups=groups, cv=cv, scoring=EURO_MAE_SCORER)
    return float(scores.mean()), float(scores.std())


def run_training(airbnb: pd.DataFrame, model_dir: Path, report_dir: Path,
                 n_iter: int = 12, folds: int = 5, leakage_demo: bool = True) -> dict:
    started = time.time()
    X, y, groups = build_dataset(airbnb)
    log.info("Dataset: %d rows, %d physical listings, %d features", len(X), len(np.unique(groups)), X.shape[1])

    # 1. Hold-out test set, split by listing.
    train_idx, test_idx = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42).split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = groups[train_idx]
    # A real check, not `assert`: Python drops asserts when run with -O.
    if set(g_train) & set(groups[test_idx]):
        raise RuntimeError("Leakage: a listing is in both the training and the test set")

    group_cv = GroupKFold(n_splits=folds)

    # 2. Leakage demo: random vs grouped folds, for a cautious model and for a
    #    model able to memorise single listings (tiny leaves).
    log.info("Leakage check...")
    random_cv = KFold(folds, shuffle=True, random_state=42)
    leakage = []
    demo_models = [("Gradient boosting, default (min 20 listings per leaf)", make_gbm),
                   ("Gradient boosting, memorising (1 listing per leaf)",
                    lambda: make_gbm(max_leaf_nodes=255, min_samples_leaf=1, max_iter=500))]
    for name, factory in demo_models if leakage_demo else []:
        random_mae, _ = cv_mae(factory(), X_train, y_train, None, random_cv)
        grouped_mae, _ = cv_mae(factory(), X_train, y_train, g_train, group_cv)
        leakage.append({"model": name, "random_split_mae": round(random_mae, 1),
                        "grouped_split_mae": round(grouped_mae, 1),
                        "fake_improvement_pct": round((1 - random_mae / grouped_mae) * 100, 1)})
        log.info("  %s", leakage[-1])

    # 3. Model comparison (grouped CV on training data only).
    log.info("Comparing models...")
    comparison = []
    for name, model in [("Baseline (median per city/room/day)", BaselineMedian()),
                        ("Ridge regression", make_ridge()),
                        ("Gradient boosting (default settings)", make_gbm())]:
        mean, std = cv_mae(model, X_train, y_train, g_train, group_cv)
        comparison.append({"model": name, "cv_mae_eur": round(mean, 1), "cv_std": round(std, 1)})
        log.info("  %-40s MAE €%.1f ± %.1f", name, mean, std)

    # 4. Hyperparameter tuning.
    log.info("Tuning gradient boosting (%d settings x %d folds)...", n_iter, folds)
    search = RandomizedSearchCV(make_gbm(), PARAM_SPACE, n_iter=n_iter, cv=group_cv,
                                scoring=EURO_MAE_SCORER, random_state=42, n_jobs=-1)
    search.fit(X_train, y_train, groups=g_train)
    best_params = search.best_params_
    comparison.append({"model": "Gradient boosting (tuned)", "cv_mae_eur": round(-search.best_score_, 1),
                       "cv_std": round(float(search.cv_results_["std_test_score"][search.best_index_]), 1)})
    log.info("  best %s -> MAE €%.1f", best_params, -search.best_score_)

    # 5. Final evaluation on the untouched test set.
    final_model = search.best_estimator_  # already refit on all training data
    test_pred = final_model.predict(X_test)
    baseline_pred = BaselineMedian().fit(X_train, y_train).predict(X_test)
    test_metrics = price_metrics(y_test, test_pred)
    baseline_metrics = price_metrics(y_test, baseline_pred)
    log.info("Test: model %s | baseline %s", test_metrics, baseline_metrics)

    per_city = pd.DataFrame(
        [{"city": c, "listings": int(m.sum()), **price_metrics(y_test[m], test_pred[m]),
          "baseline_mae_eur": price_metrics(y_test[m], baseline_pred[m])["mae_eur"]}
         for c in sorted(X_test["city"].unique()) for m in [(X_test["city"] == c).to_numpy()]]
    )

    # 6. Permutation importance: shuffle one feature, see how much worse the model gets.
    log.info("Permutation importance...")
    sample = X_test.sample(min(5000, len(X_test)), random_state=42)
    perm = permutation_importance(final_model, sample, y_test.loc[sample.index], scoring=EURO_MAE_SCORER,
                                  n_repeats=5, random_state=42, n_jobs=-1)
    importance = (pd.DataFrame({"feature": FEATURES, "mae_increase_eur": perm.importances_mean,
                                "std": perm.importances_std})
                  .sort_values("mae_increase_eur", ascending=False, ignore_index=True).round(2))

    # 7. Save everything.
    model_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = report_dir / "figures"
    joblib.dump(final_model, model_dir / "price_model.joblib")
    metadata = {
        "model": "HistGradientBoostingRegressor",
        "target": "log(price_eur)",
        "features": FEATURES,
        # Allowed values for each category, so predict.py can reject unknown input.
        "categories": {c: [str(v) for v in X[c].cat.categories] for c in CATEGORICAL},
        "params": best_params,
        "test_metrics": test_metrics,
        "baseline_test_metrics": baseline_metrics,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
    }
    (model_dir / "price_model.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    report_dir.mkdir(parents=True, exist_ok=True)
    with open(report_dir / "experiments.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({**metadata, "leakage": leakage, "cv_comparison": comparison,
                            "n_iter": n_iter, "folds": folds,
                            "seconds": round(time.time() - started)}) + "\n")

    comp_df = pd.DataFrame(comparison)
    figs = [
        charts.bar_h(comp_df, "model", "cv_mae_eur", fig_dir / "01_model_comparison.png",
                     "Cross-validated error by model (lower is better)", "Mean absolute error (EUR)",
                     fmt="€{:,.1f}"),
        charts.bar_h(per_city, "city", "mae_eur", fig_dir / "02_error_by_city.png",
                     "Test error by city", "Mean absolute error (EUR)", fmt="€{:,.0f}"),
        charts.bar_h(importance.head(10), "feature", "mae_increase_eur", fig_dir / "03_feature_importance.png",
                     "Most important features", "Increase in error when the feature is shuffled (EUR)",
                     fmt="€{:,.1f}"),
        charts.predicted_vs_actual(np.exp(y_test), np.exp(test_pred), fig_dir / "04_predicted_vs_actual.png",
                                   "Predicted vs actual price (test set)"),
    ]
    write_report(report_dir / "price_model_report.md", leakage, comp_df, best_params, test_metrics,
                 baseline_metrics, per_city, importance, figs)
    log_run("airbnb-price", f"gbm-{metadata['trained_at']}",
            params={**best_params, "n_iter": n_iter, "folds": folds, "features": len(FEATURES)},
            metrics={"test": test_metrics, "baseline": baseline_metrics,
                     # "Gradient boosting (tuned)" -> "gradient_boosting_tuned": unique per model
                     "cv_mae": {re.sub(r"\W+", "_", r["model"]).strip("_").lower(): r["cv_mae_eur"]
                                for r in comparison}},
            artifacts=[model_dir / "price_model.json", report_dir / "price_model_report.md", *figs],
            tags={"target": "log(price_eur)", "split": "grouped by listing"})
    log.info("Done in %ds", time.time() - started)
    return metadata | {"leakage": leakage, "per_city": per_city, "importance": importance}


def write_report(path, leakage, comparison, params, test, baseline, per_city, importance, figs) -> None:
    fig = lambda p: f"![{p.stem}](figures/{p.name})"  # noqa: E731
    improvement = (1 - test["mae_eur"] / baseline["mae_eur"]) * 100
    leakage_table = md_table(pd.DataFrame(leakage)) if leakage else "_Skipped in --quick mode._"
    text = f"""# Airbnb price model

_Generated by `python -m eurostay.ml.train`. Do not edit by hand._

## 1. Leakage check: random vs grouped split

76% of rows are the same flat listed twice (weekday + weekend file). A random
split puts one copy in training and the other in validation.

{leakage_table}

`random_split_mae` is what you would *report* with the wrong split;
`grouped_split_mae` is the real error on unseen listings.

## 2. Model comparison (5-fold grouped cross-validation, training set)

{md_table(comparison)}

{fig(figs[0])}

Best settings: `{params}`

## 3. Final result on the untouched test set

| | MAE (EUR) | median % error | within 20% | R² (log price) |
|---|---|---|---|---|
| Tuned gradient boosting | {test['mae_eur']} | {test['median_abs_pct_error']}% | {test['within_20pct']}% | {test['r2_log']} |
| Baseline | {baseline['mae_eur']} | {baseline['median_abs_pct_error']}% | {baseline['within_20pct']}% | {baseline['r2_log']} |

The model's MAE is **{improvement:.0f}% lower** than the baseline.

{fig(figs[3])}

### Per city

{md_table(per_city)}

{fig(figs[1])}

## 4. What drives price? (permutation importance on 5,000 test listings)

{md_table(importance)}

{fig(figs[2])}
"""
    path.write_text(text, encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train the Airbnb price model.")
    parser.add_argument("--quick", action="store_true",
                        help="3 tuning rounds instead of 12 and skip the slow leakage demo")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)

    from sqlalchemy import create_engine
    airbnb = queries.airbnb_frame(create_engine(settings.database_url.get_secret_value()))
    run_training(airbnb, PROJECT_ROOT / "models", PROJECT_ROOT / "reports" / "ml",
                 n_iter=3 if args.quick else 12, leakage_demo=not args.quick)


if __name__ == "__main__":
    main()
