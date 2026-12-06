import pandas as pd
from config import DATA_DIR

train_path = DATA_DIR / "chronic_kidney_disease_train.csv"
df = pd.read_csv(train_path)

print(df.head())
print(df.shape)       # Dimensions
print(df.info())      # Data types and non-null counts
print(df.describe())  # Numerical statistics
print(df.isna().sum()) # Missing values per column
