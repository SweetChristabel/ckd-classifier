import pandas as pd

from models import get_models, build_model_pipeline



# 1. Load prepared data
X_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
).drop(columns=["class"])
#X_test = pd.read_csv(...)
y_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
)["class"]
#y_test = pd.read_csv(...)

# 2. Get classifier models
models = get_models()

# 3. Fit on training data, transform both
pipeline = models["logistic_regression"]
pipeline.fit(X_train, y_train)


# 4. Inspect processed training data

y_pred = pipeline.predict(X_train)

results = pd.DataFrame({
    "actual": y_train,
    "predicted": y_pred
})

print((results["actual"] == results["predicted"]).value_counts())