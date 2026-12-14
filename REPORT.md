# Project Report: Calibrated Probability Scoring Model

## Objective
Build and compare two classification models that provide probability estimates, then calibrate those estimates and evaluate whether predicted confidence matches observed frequencies.

## Dataset
The project uses scikit-learn's Wisconsin Diagnostic Breast Cancer dataset. It is included with scikit-learn, so no external download is needed. The target is binary: 0 = malignant and 1 = benign. The example predicts the probability of class 1 (benign); it is an educational dataset, not a diagnostic tool.

## Models and approach
1. Logistic Regression with feature standardization.
2. Random Forest with class balancing.
3. Baseline probabilities are obtained with `predict_proba`.
4. Sigmoid (Platt-style) or isotonic calibration is learned using five-fold cross-validation on training data.
5. Both baseline and calibrated models are evaluated on the same untouched stratified test set.

## Evaluation
The experiment reports Brier score, log loss, ECE, ROC AUC, and accuracy at a 0.5 threshold. It also generates reliability diagrams and probability-distribution histograms. Brier score, log loss, and ECE assess probability quality (lower is better); ROC AUC assesses ranking (higher is better).

## Findings
Run `python calibration.py` or use the Streamlit dashboard to produce the actual numeric results. Compare the rows in `artifacts/metrics.csv`. A calibrated model should ideally move its reliability curve closer to the diagonal and reduce Brier score, log loss, and ECE. Results depend on the split and calibration method; calibration is not guaranteed to improve every metric for every model.

## Real-world importance
A probability is useful only if its scale is meaningful. In finance, healthcare, and marketing, decisions may be triggered at risk thresholds. If predictions near 0.70 correspond to positive outcomes only 0.45 of the time, decisions based on those scores can be poorly informed. Calibration makes estimated risks more interpretable and supports better threshold-based decisions.

## Limitations
ECE depends on binning; small test sets can make reliability estimates noisy. Calibration performance can drift when the real-world data distribution changes. Monitor calibration over time and recalibrate when necessary. This demonstration is not suitable for clinical use.
