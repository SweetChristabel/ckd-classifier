import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from config import DATA_DIR, RANDOM_STATE, TEST_SIZE
  
def prepare_data():

    # Fetch dataset
    chronic_kidney_disease = fetch_ucirepo(id=336)

    X = chronic_kidney_disease.data.features
    y = chronic_kidney_disease.data.targets

    # Strip whitespace from categorical/string columns
    for col in X.select_dtypes(include=["object", "str"]).columns:
        X[col] = X[col].str.strip()

    for col in y.select_dtypes(include=["object", "str"]).columns:
        y[col] = y[col].str.strip()

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    # Combine features and targets
    train_data = pd.concat([X_train, y_train], axis=1)
    test_data = pd.concat([X_test, y_test], axis=1)

    # Save processed datasets
    processed_dir = DATA_DIR / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)

    train_path = processed_dir / "chronic_kidney_disease_train.csv"
    test_path = processed_dir / "chronic_kidney_disease_test.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    return {
        "train_path": train_path,
        "test_path": test_path,
        "train_shape": train_data.shape,
        "test_shape": test_data.shape
    }
