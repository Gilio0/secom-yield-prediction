# SECOM Semiconductor Yield Prediction

Predicting manufacturing failures (pass/fail) from semiconductor process sensor data, using Logistic Regression, Random Forest, and XGBoost.

## Dataset
[SECOM](https://archive.ics.uci.edu/dataset/179/secom) from the UCI Machine Learning Repository (credit: UCI and the dataset's contributors). It has 1,567 production units with 590 sensor readings each, and only 104 fails (~6.6%). After cleaning and correlation pruning, 266 features remain.

## Method
- **Split first:** stratified 60/20/20 train / cross-validation / test (940 / 313 / 314 samples; 62 / 21 / 21 fails).
- **Leak-free preprocessing:** dropped columns (>40% missing or constant), medians, mean/std for standardization, and correlation pruning (|r| > 0.95) are all computed on the training set only and applied unchanged to CV and test.
- **Class imbalance:** balanced class weights (Logistic Regression, Random Forest) and a positive-class weight (XGBoost, ≈14.2).
- **Tuning:** hyperparameters and decision thresholds were chosen on the CV set.
- **Metrics:** PR-AUC (the random baseline is the fail rate, ~6.7%), balanced accuracy, precision/recall, and confusion matrices. Plain accuracy is avoided because "always pass" scores ~93%.
- **Feature-selection experiment:** top-k sensors via `SelectKBest`, with k chosen by 5-fold CV on the training set.
- **The test set was used once**, for the final model only.

## Results

**Model comparison on the CV set (21 fails), all features:**

| Model | PR-AUC | Balanced acc. | Fail recall | Fail precision |
|---|---|---|---|---|
| Logistic Regression | 11.5% | 66.4% | 52.4% | 16.2% |
| Random Forest | 18.0% | 73.3% | 90.5% | 12.9% |
| XGBoost | 24.9% | 75.8% | 61.9% | 30.2% |

XGBoost had the highest CV PR-AUC, so it was selected. Settings were tuned on this same CV set, so these numbers are slightly optimistic.

**Final test result (XGBoost, 314 samples, 21 fails):**

| Metric | Value |
|---|---|
| PR-AUC | 25.6% (random baseline ≈ 6.7%, about 3.8× better) |
| Balanced accuracy | 63.6% |
| Fail recall | 38.1% (8 of 21 fails caught) |
| Fail precision | 20.0% |

| | Predicted pass | Predicted fail |
|---|---|---|
| **Actual pass** | 261 | 32 |
| **Actual fail** | 13 | 8 |

**Feature selection did not help.** On CV, the reduced-feature models scored lower than the full-feature ones: XGBoost PR-AUC 18.4% (k=70) vs 24.9%, Random Forest 16.8% (k=40) vs 18.0%, and Logistic Regression 11.6% (k=185) vs 11.5%.

**Takeaways**
- The model learns real signal (PR-AUC well above the baseline), but it is far from a reliable fail detector. It misses most fails and flags many good units.
- Balanced accuracy dropped from 75.8% (CV) to 63.6% (test) because the threshold and hyperparameters were tuned on only 21 fails. PR-AUC held up (24.9% → 25.6%), so the ranking ability generalized while the tuned threshold did not.

## Limitations
- The test set has only 21 fails. Recall of 8/21 has a 95% interval of roughly 21-59%, so test metrics are very noisy.
- All model choices came from one CV set with 21 fails, so the model ranking is suggestive, not proven.
- Future work: repeated stratified cross-validation, merging train and CV for more stable tuning, and out-of-fold threshold selection.

## How to run
1. Download the SECOM data from the UCI link above and place `secom.data` and `secom_labels.data` in a folder named `secom/` next to the notebook.
2. `pip install -r requirements.txt`
3. Run `secom_yield_prediction.ipynb` top to bottom.

## Files
- `secom_yield_prediction.ipynb`: the full analysis
- `requirements.txt`: Python dependencies
