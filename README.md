# TL;DR HOW TO RUN
- Clone the repo, set up the venv, install the requirements
- To import and save the raw data, uncomment save_prepared_data() in main.py. This only needs to be done once.
- You can then use run_evaluation() to compare the models and explore their performance. To evaluate a selected model on the test set, use run_final_evaluation() with the desired model name and parameters.
- Alternatively, run inspect_raw_data(), preprocess_data() and inspect_processed_data() to examine the data preparation and preprocessing independently. Note that preprocessing is also integrated into all model evaluation pipelines.


# Chronic Kidney Disease Classification

A machine learning project that takes a real-world dataset from raw data to an evaluated classification model. The goal was to explore the complete workflow: inspecting and preparing data, building preprocessing pipelines, training models, tuning hyperparameters, and evaluating the final result.

## The dataset

The project uses the [Chronic Kidney Disease dataset](https://archive.ics.uci.edu/dataset/336/chronic+kidney+disease) from the UCI Machine Learning Repository.

- 400 observations
- 24 predictor features (14 numerical and 10 categorical)
- Binary classification: `ckd` or `notckd`
- Missing values and several suspicious measurements to investigate

## What I did

- Inspected the dataset for missing values, duplicates, inconsistent categories and suspicious measurements.
- Split the data into stratified training and test sets (80/20).
- Built a preprocessing pipeline using median and most-frequent imputation, one-hot encoding and standardisation.
- Compared a majority-class baseline against four classifiers:
  - Logistic Regression
  - Perceptron
  - Random Forest
  - Support Vector Classification (SVC)
- Used stratified five-fold cross-validation and `GridSearchCV` to tune hyperparameters.
- Selected the best model based on macro F1-score and evaluated it on the held-out test set.

Preprocessing is integrated into the model pipelines, so each cross-validation fold learns its own imputation and scaling parameters. This avoids leaking information from validation folds into training.

## Results

The SVC model achieved the best cross-validation result, with a mean macro F1-score of **0.9967**.

On the independent test set, it achieved:

| Metric | Score |
|---|---:|
| Accuracy | 97.50% |
| Macro precision | 96.88% |
| Macro recall | 98.00% |
| Macro F1-score | 97.37% |

It correctly classified 78 out of 80 observations. Both incorrect predictions were CKD cases classified as non-CKD.

---

The project is primarily about understanding and implementing a reliable machine learning workflow, rather than chasing the highest possible accuracy. The resulting model is an educational exercise, not a clinically validated diagnostic tool.