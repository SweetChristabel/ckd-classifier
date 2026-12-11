
## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```


## 2. Data Preparation and Inspection

### 2.1 Dataset

The project uses the Chronic Kidney Disease dataset from the UCI Machine
Learning Repository. It contains 400 observations, 24 predictor
variables and one binary target variable, `class`, indicating whether a
patient has chronic kidney disease (`ckd`) or does not (`notckd`).

The predictor variables consist of 14 numerical and 10 categorical
features. The dataset was selected because it provides a suitable
classification task with a mixture of data types, as well as missing and
potentially invalid values that require investigation before modelling.

### 2.2 Data Preparation and Splitting

The dataset was retrieved using the `ucimlrepo` Python package. The
features and target were separated into `X` and `y` before splitting.

The data was divided into training and test sets using an 80/20 split,
with stratification to preserve the original class distribution. A fixed
random seed of 69420 was used to ensure reproducibility.

This resulted in:

-   Training set: 320 observations
-   Test set: 80 observations

The target variable was subsequently added as a column to each
corresponding dataset before saving them as separate CSV files. This
keeps the observations and their labels together while allowing features
and targets to be separated again when loading the data for modelling.

The test set was reserved for final model evaluation. Data inspection
and subsequent model development are based on the training set to avoid
using test data to inform modelling decisions.

### 2.3 Data Inspection

An initial inspection was performed on the training set to examine its
structure, data types, distributions, missing values, categorical values
and potential anomalies.

The inspection was implemented in a separate Python module,
`data_inspection.py`, with functions for investigating different aspects
of the dataset. Diagnostic output and visualisations were also saved as
supplementary project artefacts.

**Missing values**

Missing values were found in all but none of the predictor variables:
all 24 features contain at least one missing observation. In total, the
training set contains 815 missing feature values, corresponding to
approximately 10.6% of all predictor cells.

Missingness is particularly prevalent in a few variables:

  Feature     Missing values   Percentage
  --------- ---------------- ------------
  `rbc`                  122        38.1%
  `rbcc`                 104        32.5%
  `wbcc`                  86        26.9%
  `pot`                   72        22.5%
  `sod`                   71        22.2%
  `pcv`                   57        17.8%
  `pc`                    52        16.2%

The missing values are represented as `NaN` and were handled through
the preprocessing pipeline.

**Duplicate observations**

The dataset was checked for duplicate records, both across complete
observations and across predictor variables independently of the target.
No duplicates were identified.

**Categorical values and formatting**

All categorical features were checked against their expected sets of
values. During inspection, inconsistent whitespace was identified in
some categorical entries, including a tab character in the `dm` feature.

A similar issue was found in the target variable, where two observations
contained `ckd` followed by a tab character. These formatting
inconsistencies were addressed through whitespace normalisation.

Following normalisation, no unexpected categorical values or target
labels remained.

The training target distribution was:

  Class        Observations
  ---------- --------------
  `ckd`                 200
  `notckd`              120

This represents a moderately imbalanced dataset, with approximately
62.5% of observations belonging to the CKD class.

**Numerical values and potential anomalies**

Numerical distributions were examined using descriptive statistics and
boxplots. This identified three particularly implausible measurements:

  Feature     Value Observation
  --------- ------- ----------------------------------------
  `sod`         4.5 Implausibly low sodium measurement
  `pot`        47.0 Implausibly high potassium measurement
  `pot`        39.0 Implausibly high potassium measurement

The potassium values were considered potentially affected by
decimal-point errors, but there was insufficient evidence to confidently
reconstruct their intended values. They were therefore identified for
treatment as missing values rather than being replaced with guessed
measurements. The sodium value was treated similarly.

Other extreme numerical observations were also investigated, including
high creatinine, urea and blood glucose measurements. However, extreme
values alone were not considered sufficient evidence of invalid data.
These observations were therefore retained.

### 2.4 Conclusion

The inspection established that the dataset contains substantial
missingness, a small number of formatting inconsistencies and three
numerical values considered implausible.

The following cleaning decisions were established:

-   Normalise whitespace in string-valued features and target labels.
-   Replace sodium values below 100 with missing values.
-   Replace potassium values above 10 with missing values.
-   Retain other extreme numerical observations unless further evidence
    establishes that they are invalid.
-   Preserve observations with missing values for subsequent imputation.



# 3. Preprocessing Pipeline and Validation

## 3.1 Purpose

Following data preparation and inspection, a preprocessing pipeline was
implemented to prepare the Chronic Kidney Disease dataset for machine
learning.

The pipeline handles implausible measurements, missing values, numerical
scaling and categorical encoding. It was implemented using
scikit-learn's `Pipeline` and `ColumnTransformer` classes to ensure that
the transformations are consistent and reusable.

## 3.2 Pipeline Implementation

The dataset contains 24 input features, divided into 14 numerical and 10
categorical features. Since these feature types require different
preprocessing methods, separate pipelines were created for each group.

### 3.2.1 Numerical Features

The numerical pipeline consists of three steps:

1.  **Invalid-value handling:** A custom transformer replaces
    measurements identified as implausible with missing values (`NaN`).
2.  **Missing-value imputation:** Missing values are replaced using the
    median of the respective feature.
3.  **Standardisation:** Numerical features are scaled using
    `StandardScaler`.

During the initial data investigation, several unusually high or low
measurements were identified. Further examination led to the conclusion
that two types of measurements were sufficiently implausible to be
treated as erroneous:

-   Sodium (`sod`) values below 100.
-   Potassium (`pot`) values above 10.

These values were replaced with `NaN` rather than corrected manually,
since there was insufficient evidence to establish their intended
values.

Other extreme measurements, including creatinine (`sc`), urea (`bu`) and
glucose (`bgr`), were retained. Although some observations were
unusually high, they could represent genuine medical measurements and
were not considered sufficiently implausible to justify removal.

Median imputation was selected because it is less sensitive to extreme
values than mean imputation. Standardisation transforms the numerical
features to have a mean of approximately zero and a standard deviation
of approximately one.

### 3.2.2 Categorical Features

The categorical pipeline consists of two steps:

1.  **Missing-value imputation:** Missing values are replaced with the
    most frequently occurring value in the respective feature.
2.  **One-hot encoding:** Categorical values are converted into separate
    binary columns using `OneHotEncoder`.

The encoder was configured with `handle_unknown="ignore"`, allowing the
pipeline to handle previously unseen categories when transforming new
data without producing an error.

### 3.2.3 Combining the Pipelines

The numerical and categorical pipelines are combined using a
`ColumnTransformer`, which applies each pipeline to its corresponding
feature columns.

The preprocessor returns a numerical array. Feature names are retrieved
using `get_feature_names_out()` and restored when converting the result
into a pandas DataFrame in the main script. This allows the existing
data inspection functionality to be reused without making the
preprocessing implementation dependent on pandas-specific output
formatting.

## 3.3 Applying the Preprocessor

The preprocessor was fitted and applied to the training features using
`fit_transform()`.

This means that the imputation values and scaling parameters were
learned exclusively from the training data. The same fitted
transformations can subsequently be reused without recalculating these
parameters.

The test dataset was deliberately left untouched at this stage. It will
only be transformed when the model development and selection process is
complete, prior to the final model evaluation.

## 3.4 Validation of the Processed Data

After applying the pipeline, the transformed training data was inspected
using the previously implemented data inspection functionality.

The resulting dataset contains 320 observations and 34 features,
compared to the original 24 input features. The increase in feature
count is a result of one-hot encoding: the 10 categorical features were
expanded into 20 binary columns, while the 14 numerical features
remained separate.

The inspection produced the following results:

  Validation                               Result
  ------------------------------ ----------------
  Observations                                320
  Numerical features                           14
  Encoded categorical features                 20
  Total features                               34
  Missing values                                0
  Duplicate rows                                0
  Data types                       34 × `float64`

### 3.4.1 Missing Values and Invalid Measurements

All missing values were successfully handled by the imputation steps.
The inspection confirmed that the transformed dataset contains no
remaining missing values.

The invalid-value handler also successfully replaced the identified
sodium and potassium measurements before imputation. This can be
observed in the changed standardised ranges for these features compared
with the initial preprocessing results.

### 3.4.2 Numerical Scaling

The numerical features showed means very close to zero and standard
deviations of approximately 1.001566.

This is consistent with the expected behaviour of `StandardScaler`. The
slight difference from exactly 1 is due to pandas reporting the sample
standard deviation rather than the population standard deviation.

Some numerical features still contain relatively extreme standardised
values. For example:

  Feature               Minimum   Maximum
  ------------------- --------- ---------
  Creatinine (`sc`)       -0.46     11.81
  Urea (`bu`)             -1.09      6.36
  Glucose (`bgr`)         -1.60      4.41
  Sodium (`sod`)          -5.16      3.77
  Potassium (`pot`)       -2.74      4.79

These values do not indicate a failure in the preprocessing pipeline.
Standardisation changes the scale of the data but does not remove or
limit outliers. The extreme values remaining in the data were retained
because they were not considered sufficiently implausible to be treated
as erroneous.

Removing invalid measurements also changes the mean and standard
deviation used by `StandardScaler`. Consequently, the standardised
values of the remaining observations can change even when their original
measurements remain unchanged.

### 3.4.3 Categorical Encoding

All ten categorical features were successfully encoded into binary
columns, resulting in 20 encoded features.

The earlier whitespace-related inconsistency in the `dm` feature had
also been resolved during data preparation. The encoded output contains
only the expected `dm_no` and `dm_yes` columns.

### 3.4.4 Duplicate Rows

The inspection found no duplicate rows in the processed dataset. No
duplicate observations were introduced by the preprocessing operations.

# 4. Model Training and Baseline Evaluation

## 4.1 Model Selection

After completing the data inspection and preprocessing stages, the next
step was to train and compare several classification models.

A baseline model was included to establish a reference point for
evaluating the performance of the more advanced classifiers. The
baseline used `DummyClassifier` with the `most_frequent` strategy,
meaning that it always predicts the most common class in the training
data.

Four additional classification algorithms were selected:

-   Logistic Regression
-   Perceptron
-   Random Forest
-   Support Vector Machine (SVM)

Each classifier was incorporated into a scikit-learn `Pipeline`, with
the preprocessing pipeline as its first step and the classifier as its
final step. This ensures that preprocessing is performed as part of
model fitting rather than independently beforehand.

## 4.2 Cross-Validation

The models were initially evaluated using five-fold stratified
cross-validation on the training set.

`StratifiedKFold` was used with shuffling enabled and a fixed random
state to ensure reproducible splits. Stratification preserves
approximately the same class distribution across the folds.

The preprocessing pipeline was included in each model pipeline passed to
cross-validation. Consequently, imputation, scaling and categorical
encoding were fitted independently within each training fold. This
prevents information from the validation folds from influencing the
preprocessing parameters.

## 4.3 Evaluation Metrics

The models were evaluated using four metrics:

-   **Accuracy:** The proportion of all predictions that were correct.
-   **Macro precision:** Precision calculated independently for each
    class and averaged equally.
-   **Macro recall:** Recall calculated independently for each class and
    averaged equally.
-   **Macro F1-score:** The harmonic mean of precision and recall,
    calculated for each class and averaged equally.

Macro-averaged metrics were included to give both classes equal
importance, regardless of their representation in the dataset.

## 4.4 Baseline Results

The initial cross-validation results are presented below.

  Model                   Accuracy   Precision (macro)   Recall (macro)   F1 (macro)
  --------------------- ---------- ------------------- ---------------- ------------
  Dummy                     0.6250              0.3125           0.5000       0.3846
  Logistic Regression       0.9906              0.9883           0.9925       0.9901
  Perceptron                0.9813              0.9766           0.9850       0.9803
  Random Forest             0.9906              0.9912           0.9892       0.9899
  SVM                       0.9906              0.9883           0.9925       0.9901

The baseline model performed considerably worse than the other
classifiers. This demonstrates that the dataset contains useful
predictive information that the trained models are able to capture.

All four trained classifiers achieved high cross-validation scores,
although their performance differed slightly. These initial results
provided a basis for further optimisation through hyperparameter tuning.

# 5. Hyperparameter Optimisation

## 5.1 Method

After the initial model comparison, hyperparameter tuning was performed
on the four trained classifiers.

`GridSearchCV` was used to evaluate predefined combinations of
hyperparameters through five-fold stratified cross-validation. The
complete model pipeline was passed to the search procedure, ensuring
that preprocessing was repeated independently for each fold.

The search evaluated multiple performance metrics, with macro F1-score
selected as the optimisation criterion through `refit="f1_macro"`.

For each classifier, the search recorded the mean and standard deviation
of the cross-validation scores, the individual fold scores, and the
corresponding hyperparameter combinations.

## 5.2 Hyperparameter Search Spaces

The following hyperparameters were investigated:

**Logistic Regression** - Regularisation strength (`C`): 0.01, 0.1, 1,
10, 100. - `l1_ratio`: 0 and 1. - Solver: `liblinear`.

**Perceptron** - Regularisation strength (`alpha`): 0.0001, 0.001, 0.01,
0.1. - Penalty: none, L1, L2 and elastic net.

**Random Forest** - Number of estimators: 50, 100 and 200. - Maximum
tree depth: unlimited, 5, 10 and 20. - Minimum samples required to split
a node: 2, 5 and 10. - Minimum samples per leaf: 1, 2 and 4.

**Support Vector Machine** - Kernel: linear, radial basis function (RBF)
and polynomial. - Regularisation strength (`C`): 0.1, 1, 10 and 100. -
Gamma: `scale` and `auto` for the RBF and polynomial kernels.

## 5.3 Tuning Results

The best configurations for each classifier are summarised below.

  ----------------------------------------------------------------------------
  Model           Best                 Mean CV F1 (macro)   Standard deviation
                  hyperparameters                         
  --------------- ------------------ -------------------- --------------------
  Logistic        C=1, l1_ratio=0,               0.990129             0.013141
  Regression      solver=liblinear                        

  Perceptron      alpha=0.001,                   0.983516             0.010379
                  penalty=l1                              

  Random Forest   50 estimators,                 0.993331             0.008168
                  depth=10, min                           
                  split=5, min                            
                  leaf=2                                  

  SVM             C=1, polynomial                0.996693             0.006613
                  kernel,                                 
                  gamma=scale                             
  ----------------------------------------------------------------------------

The results show that hyperparameter tuning improved the best
cross-validation F1-score for Random Forest and SVM compared with their
initial configurations. Logistic Regression retained the same best
score, while the Perceptron achieved a slightly higher score than in its
initial evaluation.

Some parameter combinations produced identical best scores. For example,
two SVM configurations achieved the same mean F1-score and standard
deviation. GridSearchCV selected one of these configurations as its best
estimator.

The full cross-validation results, including individual fold scores and
all tested parameter combinations, were exported to CSV files for
documentation and further analysis.

# 6. Model Selection

## 6.1 Comparison of Tuned Models

The tuned models were compared primarily on their mean cross-validation
macro F1-score. The standard deviation was also considered as an
indication of how consistently each configuration performed across the
five folds.

The Support Vector Machine achieved the highest mean macro F1-score of
0.996693, with a standard deviation of 0.006613. It therefore
demonstrated both the strongest average performance and the lowest
variation among the four tuned models.

Random Forest was the closest competitor, with a mean macro F1-score of
0.993331. Logistic Regression and Perceptron achieved slightly lower
scores.

## 6.2 Selected Model

Based on the cross-validation results, the Support Vector Machine was
selected for final evaluation.

The selected configuration was:

-   Classifier: `SVC`
-   Kernel: `poly`
-   Regularisation parameter (`C`): 1
-   Gamma: `scale`

A second configuration, using `C=10` and `gamma=auto`, achieved an
identical cross-validation score. The configuration selected by
GridSearchCV was retained.

The difference between SVM and Random Forest was relatively small, so
the results should not be interpreted as evidence that SVM is
universally superior. The selection is based specifically on the
performance observed during this experiment.
