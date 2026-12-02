# Machine Failure Prediction

Predicting abnormal machine status from factory sensor readings, on a dataset where only 3.4% of readings are
failures.

Individual project for a machine learning module (2025).

## Problem

A factory wants to know when a machine is about to fail, using readings it already collects: temperatures,
rotation speed, torque, tool wear and product quality. Failures are rare (678 of 20,000 readings), so a model can
look accurate while missing almost every failure.

## Data

20,000 readings with 7 sensor and product columns and a `Machine Status` target (0 = normal, 1 = abnormal).
Three columns have missing values: Quality (991), Process T (400) and Rotation Speed (1,188). The dataset was
provided by the school and is not included in this repository.

## Approach

1. **EDA:** target balance, feature distributions and missing values.
2. **Preprocessing, in an order that avoids data leakage:**
   - drop the two ID columns
   - encode Quality as ordinal (L = 0, M = 1, H = 2)
   - **split 80/20 (stratified) first**, then fill missing values with the training set's mode and medians, so the
     test set never influences training
   - add `Temp_Difference` (Process T minus Ambient T), built only from sensor readings
   - scale with StandardScaler fitted on the training set only
3. **Models:** Logistic Regression, Random Forest and Gradient Boosting, compared against a do-nothing baseline
   (`DummyClassifier`) that always predicts "normal".
4. **Evaluation on precision, recall and F1**, not just accuracy, plus 5-fold cross-validation and ROC-AUC.
5. **Tuning:** grid search over 216 Random Forest settings with 5-fold cross-validation.

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Do-nothing baseline | 96.6% | 0.00 | 0.00 | 0.00 | 0.50 |
| Logistic Regression | 97.2% | 0.82 | 0.21 | 0.33 | 0.89 |
| Gradient Boosting | 99.0% | 0.99 | 0.70 | 0.82 | 0.98 |
| **Random Forest** | **99.3%** | **0.99** | **0.80** | **0.89** | **1.00** |

(Random Forest ROC-AUC is 0.998.)

- The baseline scores **96.6% accuracy while catching zero failures**. This is why accuracy alone is misleading
  here, and why the models are ranked by F1.
- Logistic Regression looks good on accuracy (97.2%) but finds only 21% of failures.
- **Random Forest** catches 80% of failures (109 of 136 in the test set) with only 1 false alarm out of 3,864
  normal readings.
- Tuning picked settings that gave the same test performance as the default Random Forest, so the default
  settings were already a good fit.
- Most important features: torque, rotation speed, tool wear and the engineered `Temp_Difference`.

## What I learned

- On imbalanced data, always compare against a do-nothing baseline. It shows how much accuracy is "free".
- Split the data before filling missing values or scaling. Otherwise statistics from the test set leak into
  training. An earlier version of this notebook filled missing values before the split. Fixing the order did
  not change the results here, but it is the correct practice.

## Run it

Put `factory_data.csv` in this folder, then:

```
pip install -r requirements.txt
```

Open `machine_failure_prediction.ipynb` and run all cells. The grid search runs one fit at a time
(`n_jobs=1`) to keep memory use low, so it can take around an hour. Raise `n_jobs` on a machine with more memory.

## Tech

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn
