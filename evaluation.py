from sklearn.metrics import make_scorer, confusion_matrix, classification_report, accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_validate, GridSearchCV
from pathlib import Path
from config import RANDOM_STATE, CV_FOLDS, ZERO_DIVISION
from models import get_models, get_param_grids
import pandas as pd

CV_SCORING = {
    "accuracy": "accuracy",
    "precision_macro": make_scorer(
        precision_score, average="macro", zero_division=ZERO_DIVISION
    ),
    "recall_macro": make_scorer(
        recall_score, average="macro", zero_division=ZERO_DIVISION
    ),
    "f1_macro": make_scorer(
        f1_score, average="macro", zero_division=ZERO_DIVISION
    )
}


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


def save_final_evaluation_results(final_results):

    output_dir = Path("results/final_evaluation")
    output_dir.mkdir(parents=True, exist_ok=True)

    # Metrics and model configuration
    metadata = {
        "model": final_results["model_name"],
        "best_params": str(final_results["best_params"]),
        **final_results["metrics"]
    }

    pd.DataFrame([metadata]).to_csv(
        output_dir / "metrics.csv",
        index=False
    )

    # Confusion matrix
    labels = final_results["model"].classes_

    pd.DataFrame(
        final_results["confusion_matrix"],
        index=labels,
        columns=labels
    ).to_csv(output_dir / "confusion_matrix.csv")

    # Classification report
    pd.DataFrame(
        final_results["classification_report"]
    ).transpose().to_csv(
        output_dir / "classification_report.csv"
    )

def run_evaluation(X_train, y_train, export_results=True):

    models = get_models()
    results = {}

    # 1. Baseline model comparison
    for name, model in models.items():
        print(f"Evaluating {name}...")

        cv_results = evaluate_model(model, X_train, y_train)

        results[name] = {
            metric: cv_results[f"test_{metric}"].mean()
            for metric in CV_SCORING
        }

    # 2. Hyperparameter tuning
    param_grids = get_param_grids()
    tuning_results = {}

    for name, model in models.items():
        if name not in param_grids:  # Skip dummy
            continue

        print(f"Tuning {name}...")

        search = hyperparameter_tuning(
            model,
            param_grids[name],
            X_train,
            y_train
        )

        tuning_results[name] = {
            "best_score": search.best_score_,
            "best_params": search.best_params_,
            "cv_results": pd.DataFrame(search.cv_results_)
        }

    # 3. Display best configurations
    for name, result in tuning_results.items():
        cv = result["cv_results"]
        best = cv.loc[cv["rank_test_f1_macro"] == 1]

        print(f"\n{name}")
        print(best[
            ["params", "mean_test_f1_macro", "std_test_f1_macro"]
        ])

    # 4. Export results
    if export_results:
        save_model_selection_results(results, tuning_results)

    return results, tuning_results

def run_final_evaluation(
    X_train,
    y_train,
    X_test,
    y_test,
    model_name,
    best_params=None,
    export_results=True
):
    models = get_models()

    if model_name not in models:
        raise ValueError(f"Unknown model: {model_name}")

    model = models[model_name]


    if best_params:
        model.set_params(**best_params)

    # Fit and predict
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    # Calculate metrics
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision_macro": precision_score(
            y_test, y_pred, average="macro", zero_division=ZERO_DIVISION
        ),
        "recall_macro": recall_score(
            y_test, y_pred, average="macro", zero_division=ZERO_DIVISION
        ),
        "f1_macro": f1_score(
            y_test, y_pred, average="macro", zero_division=ZERO_DIVISION
        )
    }

    # Compile results
    final_results = {
        "model_name": model_name,
        "best_params": best_params,
        "model": model,
        "predictions": y_pred,
        "metrics": metrics,
        "confusion_matrix": confusion_matrix(
            y_test, y_pred, labels=model.classes_
        ),
        "classification_report": classification_report(
            y_test, y_pred, output_dict=True, zero_division=ZERO_DIVISION
        )
    }

    if export_results:
        save_final_evaluation_results(final_results)

    return final_results