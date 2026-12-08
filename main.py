import pandas as pd

from preprocessing import build_preprocessor
from data_inspection import inspect_dataframe



# 1. Load prepared data
X_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
).drop(columns=["class"])
#X_test = pd.read_csv(...)
y_train = pd.read_csv(
    "data/processed/chronic_kidney_disease_train.csv"
)["class"]
#y_test = pd.read_csv(...)

# 2. Build preprocessing pipeline
preprocessor = build_preprocessor()

# 3. Fit on training data, transform both
X_train_processed = preprocessor.fit_transform(X_train)
#X_test_processed = preprocessor.transform(X_test)

# 4. Inspect processed training data

X_train_processed = pd.DataFrame(
    X_train_processed,
    columns=preprocessor.get_feature_names_out(),
    index=X_train.index
)

inspect_dataframe(X_train_processed, name="processed_train_data")