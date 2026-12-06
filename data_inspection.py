import pandas as pd
import contextlib
import matplotlib.pyplot as plt
from config import DATA_DIR

INSPECTION_DIR = DATA_DIR / "inspected"



def investigate_general(X):
    print(X.head())
    print(X.shape)       # Dimensions
    print(X.info())      # Data types and non-null counts
    print(X.isna().sum()) # Missing values per column

    for col in X.select_dtypes(include="str").columns:
        print(f"\n{col}")
        print(X[col].value_counts(dropna=False))

    print(X.select_dtypes(include="number").describe().T)


def investigate_duplicates(df, X):
    print("\n--- DUPLICATES ---\n")
    print("Full duplicates:", df.duplicated().sum())

    feature_duplicates = X.duplicated(keep=False)
    print("Duplicate feature rows:", feature_duplicates.sum())

    if feature_duplicates.any():
        print(df[feature_duplicates].sort_values(by=list(X.columns)))


def investigate_missing(X):
    print("\n--- MISSING VALUES ---\n")
    print("Total missing values:", X.isna().sum().sum())

    print("\nRows with most missing values:")
    print(X.isna().sum(axis=1).sort_values(ascending=False).head(10))

    print("\nMissing values per column (%):")
    print((X.isna().mean() * 100).round(1).sort_values(ascending=False))


def investigate_categories(X):
    print("\n--- CATEGORICAL VALUES ---\n")
    expected_categories = {
        "rbc": ["normal", "abnormal"],
        "pc": ["normal", "abnormal"],
        "pcc": ["present", "notpresent"],
        "ba": ["present", "notpresent"],
        "htn": ["yes", "no"],
        "dm": ["yes", "no"],
        "cad": ["yes", "no"],
        "appet": ["good", "poor"],
        "pe": ["yes", "no"],
        "ane": ["yes", "no"]
    }

    for col, expected in expected_categories.items():
        if col not in X.columns:
            continue

        actual = X[col].dropna().unique()
        unexpected = [v for v in actual if v not in expected]
        print(f"{col}: unexpected values = {unexpected}")


def investigate_suspicious(X):
    print("\n--- SUSPICIOUS VALUES ---\n")

    
    thresholds = {
        "sod": 100,
        "pot": 10,
        "sc": 20,
        "bu": 200,
        "bgr": 300
    }

    for col, threshold in thresholds.items():
        if col not in X.columns:
            continue
        if col == "sod":
            suspicious = X[X[col] < threshold]
        else:
            suspicious = X[X[col] > threshold]

        print(f"\n{col}:")
        print(suspicious)

        X.boxplot(column=col)
        plt.title(col)
        plt.savefig(INSPECTION_DIR / f"{col}_boxplot.png", bbox_inches="tight")
        plt.close()


def investigate_target(y):
    print("\n--- TARGET DISTRIBUTION ---\n")
    print(y.value_counts(dropna=False))

    print("\nUnexpected target values:")
    print(y.loc[
        ~y.isin(["ckd", "notckd"])
    ].unique())


def inspect_dataframe(df, name="inspection_report", inspect_suspicious=False, inspect_categories=False):
    INSPECTION_DIR.mkdir(parents=True, exist_ok=True)
    # Split features and target if target exists

    X = df.drop(columns=["class"]) if "class" in df.columns else df
    y = df["class"] if "class" in df.columns else None




    with open(INSPECTION_DIR / f"{name}.txt", "w") as f:
        with contextlib.redirect_stdout(f):
            investigate_general(X)
            investigate_duplicates(df, X)
            investigate_missing(X)

            if inspect_categories:
                investigate_categories(X)

            if inspect_suspicious:
                investigate_suspicious(X)

            if y is not None:
                investigate_target(y)



if __name__ == "__main__":
    df = pd.read_csv(
        DATA_DIR / "processed" / "chronic_kidney_disease_train.csv"
    )


    inspect_dataframe(
        df,
        name="raw_data",
        inspect_suspicious=True,
        inspect_categories=True
    )