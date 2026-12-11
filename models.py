from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression, Perceptron 
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC

from sklearn.pipeline import Pipeline
from preprocessing import build_preprocessor

def build_model_pipeline(classifier):
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", classifier)
    ])

def get_models():
    return {
        "dummy": build_model_pipeline(DummyClassifier(strategy="most_frequent")),
        "logistic_regression": build_model_pipeline(LogisticRegression(max_iter=1000)),
        "perceptron": build_model_pipeline(Perceptron(max_iter=1000)),
        "random_forest": build_model_pipeline(RandomForestClassifier()),
        "svm": build_model_pipeline(SVC())
    }

def get_param_grids():
    return {
        "logistic_regression": {
            "classifier__C": [0.01, 0.1, 1, 10, 100],
            "classifier__l1_ratio": [0, 1],
            "classifier__solver": ["liblinear"]
        },

        "perceptron": {
            "classifier__alpha": [0.0001, 0.001, 0.01, 0.1],
            "classifier__penalty": [None, "l1", "l2", "elasticnet"]
        },

        "random_forest": {
            "classifier__n_estimators": [50, 100, 200],
            "classifier__max_depth": [None, 5, 10, 20],
            "classifier__min_samples_split": [2, 5, 10],
            "classifier__min_samples_leaf": [1, 2, 4]
        },

        "svm": [
            {
                "classifier__kernel": ["linear"],
                "classifier__C": [0.1, 1, 10, 100]
            },
            {
                "classifier__kernel": ["rbf", "poly"],
                "classifier__C": [0.1, 1, 10, 100],
                "classifier__gamma": ["scale", "auto"]
            }
        ]
    }
