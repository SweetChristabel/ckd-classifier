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