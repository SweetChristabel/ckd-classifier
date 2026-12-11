import pandas as pd

from models import get_models, get_param_grids
from evaluation import evaluate_model, hyperparameter_tuning, save_model_selection_results
from config import CV_SCORING

rawdata = pd.read_csv("data/processed/chronic_kidney_disease_train.csv")
# 1. Load prepared data
X_train = rawdata.drop(columns=["class"])
#X_test = pd.read_csv(...)
y_train = rawdata["class"]
#y_test = pd.read_csv(...)





models = get_models()
results = {}

for name, model in models.items():
    print(f"Evaluating {name}...")
    cv_results = evaluate_model(model, X_train, y_train)
    results[name] = {
        metric: cv_results[f"test_{metric}"].mean()
        for metric in CV_SCORING
    }

param_grids = get_param_grids()
tuning_results = {}

for name, model in models.items():
    if name not in param_grids: #dummy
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


for name, result in tuning_results.items():
    cv = result["cv_results"]
    best = cv.loc[cv["rank_test_f1_macro"] == 1]

    print(f"\n{name}")
    print(best[
        ["params", "mean_test_f1_macro", "std_test_f1_macro"]
    ])

save_model_selection_results(results, tuning_results)
