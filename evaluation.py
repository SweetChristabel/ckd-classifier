from sklearn.model_selection import StratifiedKFold, cross_validate

from config import RANDOM_STATE, CV_FOLDS, CV_SCORING

def get_cv():
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

def evaluate_model(model, X, y):
    cv = get_cv()
    scoring = CV_SCORING
    results = cross_validate(model, X, y, cv=cv, scoring=scoring)
    return results