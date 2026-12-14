# Calibrated Probability Scoring Model

A complete Python project that trains two classifiers, calibrates their probability outputs, evaluates calibration, and displays visual comparisons in a Streamlit dashboard.

## Features
- Logistic Regression and Random Forest classifiers.
- Probability estimates (`predict_proba`) rather than only hard labels.
- Platt-style sigmoid calibration and isotonic regression (selectable in the dashboard).
- Reliability diagrams and predicted-probability histograms.
- Brier score, log loss, Expected Calibration Error (ECE), ROC AUC, and threshold accuracy.
- Streamlit dashboard and saved model artifacts.

## Project structure
```text
calibrated_probability_scoring/
├── app.py
├── calibration.py
├── requirements.txt
├── README.md
└── artifacts/                 # created after training
    ├── metrics.csv
    ├── reliability_diagrams.png
    ├── probability_comparison.png
    ├── calibrated_models.joblib
    └── experiment_info.json
```

## Requirements
- Python 3.10 or newer
- Internet is not required; the dataset ships with scikit-learn.

## Windows setup (PowerShell)
```powershell
# 1. Open this folder in VS Code
# 2. Create and activate a virtual environment
py -m venv .venv
.\.venv\Scripts\Activate.ps1

# If PowerShell blocks activation, run:
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
python -m pip install --upgrade pip
pip install -r requirements.txt

# 4. Train and evaluate models
python calibration.py

# 5. Start the web dashboard
streamlit run app.py
```
Open the local URL printed in the terminal, normally **http://localhost:8501**.

## macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python calibration.py
streamlit run app.py
```

## Calibration methods
- **Sigmoid (Platt scaling):** learns a logistic mapping from model scores to probabilities. Often a stable choice with smaller calibration sets.
- **Isotonic regression:** learns a flexible monotonic mapping. It can fit more complex distortions but may overfit when calibration data is limited.

The dashboard lets you choose either method and retrain.

## Metrics
- **Brier score:** mean squared error between predicted probabilities and binary outcomes; lower is better.
- **Log loss:** penalizes confident incorrect probabilities; lower is better.
- **ECE:** weighted average absolute difference between average predicted probability and observed positive frequency across probability bins; lower is better.
- **ROC AUC:** measures ranking quality; higher is better. It is not a calibration metric.
- **Accuracy @ 0.5:** hard-label accuracy at a fixed threshold; included for context only.

## Methodology
1. Load the Wisconsin Diagnostic Breast Cancer dataset from scikit-learn.
2. Split once into stratified train and untouched test partitions.
3. Fit each baseline classifier on the training partition.
4. Fit `CalibratedClassifierCV` using 5-fold cross-validation on training data only.
5. Evaluate baseline and calibrated probability scores on the same untouched test partition.
6. Save the metrics, plots, and calibrated models to `artifacts/`.

Calibration is evaluated on held-out test observations. ECE depends on bin count and binning strategy, so interpret it alongside reliability diagrams, Brier score, and log loss.

## Brief findings report
After running the experiment, open `artifacts/metrics.csv` for the measured results. Calibration is useful when decisions depend on risk thresholds: a well-calibrated model's 0.70 predictions should be positive about 70% of the time over many comparable cases. A model can rank cases well (high ROC AUC) while still producing overconfident or underconfident probabilities. Calibration aims to improve the trustworthiness of the probability scale; it does not guarantee higher accuracy or AUC.

**Important:** The dataset is for learning and this project is not a medical device. Do not use its predictions for diagnosis or treatment.
