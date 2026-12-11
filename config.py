from pathlib import Path

# Reproducibility
RANDOM_STATE = 69420

# Dataset preparation
TEST_SIZE = 0.2

# Cross-validation
CV_FOLDS = 5
CV_SCORING = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]

# Preprocessing
NUMERIC_IMPUTER_STRATEGY = "median"
CATEGORICAL_IMPUTER_STRATEGY = "most_frequent"

# Evaluation
ZERO_DIVISION = 0

# Paths
PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"