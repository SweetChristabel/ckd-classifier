import pandas as pd

from models import get_models
from evaluation import evaluate_model
from config import CV_SCORING


# 1. Load prepared data
X_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
).drop(columns=["class"])
#X_test = pd.read_csv(...)
y_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
)["class"]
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


results_df = pd.DataFrame.from_dict(
    results,
    orient="index"
)

print(results_df.round(4))