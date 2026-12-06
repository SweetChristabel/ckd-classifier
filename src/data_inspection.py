import pandas as pd
import contextlib
import matplotlib.pyplot as plt
from config import DATA_DIR


INSPECTION_DIR = DATA_DIR / "inspected"
train_path = DATA_DIR / "processed" / "chronic_kidney_disease_train.csv"
df = pd.read_csv(train_path)
for col in df.select_dtypes(include=["str"]).columns: #cleans up whitespace from dataframe
        df[col] = df[col].str.strip()

X = df.drop(columns=["class"])
y = df["class"]




def investigate_general():
    print(X.head())
    print(X.shape)       # Dimensions
    print(X.info())      # Data types and non-null counts
    print(X.isna().sum()) # Missing values per column

    for col in X.select_dtypes(include="str").columns:
        print(f"\n{col}")
        print(X[col].value_counts(dropna=False))


    print(X.select_dtypes(include="number").describe().T)


def investigate_duplicates():
    print("\n--- DUPLICATES ---\n")
    # Identical complete records
    print("Full duplicates:", df.duplicated().sum())

    # Identical features, regardless of target
    feature_duplicates = X.duplicated(keep=False)

    print("Duplicate feature rows:", feature_duplicates.sum())

    if feature_duplicates.any():
        print(df[feature_duplicates].sort_values(by=list(X.columns)))

def investigate_missing():
    print("\n--- MISSING VALUES ---\n")
    print("Total missing values:", X.isna().sum().sum())

    print("\nRows with most missing values:")
    print(X.isna().sum(axis=1).sort_values(ascending=False).head(10))

    print("\nMissing values per column (%):")
    print((X.isna().mean() * 100).round(1).sort_values(ascending=False))

def investigate_categories():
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
        actual = X[col].dropna().unique()
        unexpected = [v for v in actual if v not in expected]

        print(f"{col}: unexpected values = {unexpected}")

def investigate_suspicious():
    print("\n--- SUSPICIOUS VALUES ---\n")

    # Sodium
    print(X[X["sod"] < 100])

    # Potassium
    print(X[X["pot"] > 10])

    # Creatinine
    print(X[X["sc"] > 20])

    # Urea
    print(X[X["bu"] > 200])

    # Blood glucose
    print(X[X["bgr"] > 300])

    columns = ["sod", "pot", "sc", "bu", "bgr"]

    for col in columns:
        X.boxplot(column=col)
        plt.title(col)
        plt.savefig(INSPECTION_DIR / f"{col}_boxplot.png", bbox_inches="tight")
        plt.close()

    print(X.loc[X["sod"] < 100, ["sod", "age", "sc", "bu"]])
    print(X.loc[X["pot"] > 10, ["pot", "age", "sc", "bu"]])


def investigate_target():
    print("\n--- TARGET DISTRIBUTION ---\n")
    print(y.value_counts(dropna=False))

    print("\nUnexpected target values:")
    print(y.loc[
        ~y.isin(["ckd", "notckd"])
    ].unique())

if __name__ == "__main__":
    INSPECTION_DIR.mkdir(parents=True, exist_ok=True)
    with open(INSPECTION_DIR / "inspection_report.txt", "w") as f:
        with contextlib.redirect_stdout(f):
            investigate_general()
            investigate_duplicates()
            investigate_missing()
            investigate_categories()
            investigate_suspicious()
            investigate_target()