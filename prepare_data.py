from ucimlrepo import fetch_ucirepo
from sklearn.model_selection import train_test_split
from config import RANDOM_STATE, TEST_SIZE
  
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


with open('data/chronic_kidney_disease_train.csv', 'w') as f:
    X_train.to_csv(f, index=False)
    f.write('\n')
    y_train.to_csv(f, index=False)

with open('data/chronic_kidney_disease_test.csv', 'w') as f:
    X_test.to_csv(f, index=False)
    f.write('\n')
    y_test.to_csv(f, index=False)