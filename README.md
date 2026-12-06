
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

### 2.4 Summary and Next Steps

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

The next stage is to implement these deterministic cleaning rules and
construct a scikit-learn preprocessing pipeline. The pipeline will
handle numerical imputation and scaling, as well as categorical
imputation and encoding. These transformations will be fitted within the
cross-validation process to prevent information leakage between training
and validation data.
