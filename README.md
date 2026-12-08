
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


