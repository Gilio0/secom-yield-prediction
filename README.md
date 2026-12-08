# SECOM Semiconductor Yield Prediction

## Project goal

Predict semiconductor manufacturing failures from the SECOM sensor measurements. The notebook explores three classifiers: Logistic Regression, Random Forest, and XGBoost.

## Dataset

This project uses the **SECOM** dataset from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom). Credit: UCI Machine Learning Repository and the dataset's contributors.

The notebook loads the sensor measurements and labels from the SECOM data files. The dataset contains 1,567 samples and 590 sensor features before preprocessing.

## Method

- **Stratified data split:** the notebook separates the raw data into training, cross-validation, and test sets before fitting preprocessing steps.
- **Leak-free preprocessing:** feature filtering, median imputation, standardization, and correlation pruning are determined using the training split, then applied to the other splits. The correlation-pruning threshold is an absolute Pearson correlation greater than 0.95.
- **Class imbalance:** Logistic Regression uses balanced class weights; Random Forest evaluates balanced class-weight options; XGBoost uses a positive-class weight derived from the training labels.
- **Models:** Logistic Regression, Random Forest, and XGBoost are trained and compared. Model settings and decision thresholds are selected using the cross-validation split.
- **Evaluation:** the notebook uses PR-AUC and balanced accuracy, alongside confusion matrices and classification reports. Its final test-evaluation section evaluates the selected full-feature XGBoost model on the held-out test set.

## Results and limitations

The test set contains only **21 fail samples**. With so few positive examples, test metrics are noisy and can change noticeably with a small number of predictions. Interpret the test results with this limitation in mind.

## Files

- `Semiconductior.ipynb` — original Jupyter notebook, uploaded without editing or re-running.
- `requirements.txt` — Python libraries imported by the notebook.
