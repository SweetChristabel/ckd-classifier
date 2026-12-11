from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from pathlib import Path
from config import RANDOM_STATE, CV_FOLDS, CV_SCORING
import pandas as pd

def get_cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

def evaluate_model(model, X, y):
    cv = get_cv()
    scoring = CV_SCORING
    results = cross_validate(model, X, y, cv=cv, scoring=scoring)
    return results

def hyperparameter_tuning(model, param_grid, X, y):
    cv = get_cv()
    scoring = CV_SCORING
    grid_search = GridSearchCV(model, param_grid, cv=cv, scoring=scoring, refit="f1_macro")
    grid_search.fit(X, y)
    return grid_search


def save_model_selection_results(baseline_results, tuning_results):
    results_dir = Path("results")
    tuning_dir = results_dir / "tuning"

    tuning_dir.mkdir(parents=True, exist_ok=True)

    # 1. Save baseline comparison
    baseline_df = pd.DataFrame.from_dict(
        baseline_results,
        orient="index"
    )

    baseline_df.to_csv(
        results_dir / "baseline_comparison.csv",
        index=True
    )

    # 2. Save individual hyperparameter search results
    summary = []

    for name, result in tuning_results.items():

        # Save complete CV results
        result["cv_results"].to_csv(
            tuning_dir / f"{name}.csv",
            index=False
        )

        # Collect best configuration
        summary.append({
            "model": name,
            "best_params": result["best_params"],
            "mean_cv_f1_macro": result["best_score"],
        })

    # 3. Save model selection summary
    pd.DataFrame(summary).to_csv(
        results_dir / "model_selection_summary.csv",
        index=False
    )