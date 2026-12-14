import streamlit as st
import pandas as pd
from pathlib import Path
from calibration import run_experiment, ARTIFACTS

st.set_page_config(page_title="Calibrated Probability Scoring", page_icon="📊", layout="wide")
st.title("📊 Calibrated Probability Scoring Model")
st.write("Compare raw classifier probabilities with calibrated probabilities. The demo uses the built-in Wisconsin breast cancer dataset.")
st.info("Educational demonstration only — not a clinical diagnostic tool.")

method = st.sidebar.selectbox("Calibration method", ["sigmoid", "isotonic"])
if st.sidebar.button("Train / refresh experiment", type="primary"):
    with st.spinner("Training models and evaluating calibration..."):
        run_experiment(method)
    st.success("Experiment completed. Artifacts saved.")

metrics_path = ARTIFACTS / "metrics.csv"
if not metrics_path.exists():
    st.warning("No experiment found yet. Click **Train / refresh experiment** in the sidebar.")
    st.stop()

metrics = pd.read_csv(metrics_path)
st.subheader("Model performance")
st.caption("Lower Brier score, log loss, and ECE are better. Higher ROC AUC is better.")
st.dataframe(metrics.style.format({
    "Brier Score":"{:.4f}", "Log Loss":"{:.4f}", "ECE":"{:.4f}",
    "ROC AUC":"{:.4f}", "Accuracy @ 0.5":"{:.3f}"
}), use_container_width=True)

left, right = st.columns(2)
with left:
    st.subheader("Reliability diagrams")
    p = ARTIFACTS / "reliability_diagrams.png"
    if p.exists(): st.image(str(p), use_container_width=True)
with right:
    st.subheader("Probability distribution comparison")
    p = ARTIFACTS / "probability_comparison.png"
    if p.exists(): st.image(str(p), use_container_width=True)

st.subheader("How to interpret the charts")
st.markdown("""
- The diagonal in a reliability diagram represents perfect calibration.
- A point at predicted probability 0.70 should correspond to roughly 70% positive outcomes.
- ECE summarizes the weighted difference between confidence and observed frequency across bins.
- Calibration can improve probability accuracy without necessarily improving ranking (ROC AUC).
""")
st.subheader("Try a probability score")
try:
    import joblib
    from sklearn.datasets import load_breast_cancer
    models = joblib.load(ARTIFACTS / "calibrated_models.joblib")
    data = load_breast_cancer(as_frame=True)
    sample_id = st.slider("Choose a held-out example", 0, len(data.data)-1, 0)
    sample = data.data.iloc[[sample_id]]
    cols = st.columns(2)
    for col, (name, model) in zip(cols, models.items()):
        prob = float(model.predict_proba(sample)[0, 1])
        col.metric(name, f"{prob:.1%}", help="Probability of target class 1 in the dataset.")
except Exception as exc:
    st.caption(f"Prediction preview will be available after training: {exc}")

st.caption("Dataset: scikit-learn load_breast_cancer. Target class 1 is malignant? See note below.")
st.caption("Dataset target mapping: 0 = malignant, 1 = benign. This demo models class 1 (benign); probabilities are explicitly labeled as class 1.")
