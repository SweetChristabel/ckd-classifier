import pandas as pd

from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from config import DATA_DIR, RANDOM_STATE, TEST_SIZE
  
# fetch dataset 
chronic_kidney_disease = fetch_ucirepo(id=336) 
  
# data (as pandas dataframes) 
X = chronic_kidney_disease.data.features 
y = chronic_kidney_disease.data.targets 
  

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    random_state=RANDOM_STATE,
    stratify=y
)

print(X_train.shape)
print(X_test.shape)

train_path = DATA_DIR / "chronic_kidney_disease_train.csv"
test_path = DATA_DIR / "chronic_kidney_disease_test.csv"

X_train.to_csv(train_path, index=False)
X_test.to_csv(test_path, index=False)


print(pd.read_csv(train_path).shape)
print(pd.read_csv(test_path).shape)