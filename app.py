import json
from pathlib import Path
import pandas as pd
import streamlit as st
import joblib

BASE = Path(__file__).resolve().parent
META = json.loads((BASE / "model3_metadata.json").read_text(encoding="utf-8"))
MODEL = joblib.load(BASE / "model3_extratrees_12item.joblib.gz")

st.set_page_config(page_title="Model 3 risk calculator", page_icon="🧮", layout="wide")

st.title("Model 3: 12-item categorical risk-factor calculator")
st.caption("Simplified ExtraTrees model for postoperative complication risk after cervical spine surgery")

features = META["features"]
feature_defs = META["feature_definitions"]
threshold = float(META["threshold"])

def risk_group(score: int):
    if score <= 2:
        return "Low risk burden"
    if score <= 5:
        return "Moderate risk burden"
    return "High risk burden"

def predict_df(df: pd.DataFrame):
    x = df.copy()
    for f in features:
        if f not in x.columns:
            x[f] = 0
    x = x[features]
    x = x.apply(pd.to_numeric, errors="coerce").fillna(0)
    x = (x > 0).astype(int)
    prob = MODEL.predict_proba(x)[:, 1]
    score = x.sum(axis=1)
    pred = (prob >= threshold).astype(int)
    out = x.copy()
    out.insert(0, "Predicted_probability", prob)
    out.insert(1, "Predicted_risk_percent", (prob * 100).round(2))
    out.insert(2, "Predicted_class", ["Complication" if v == 1 else "No complication" for v in pred])
    out.insert(3, "Risk_burden_score", score)
    out.insert(4, "Risk_burden_group", [risk_group(int(s)) for s in score])
    return out

with st.sidebar:
    st.header("Model information")
    st.metric("Model", META["model_name"])
    st.metric("Validation AUC", f"{META['validation_auc']:.3f}")
    st.metric("Decision threshold", f"{threshold:.3f}")
    st.write(f"Training cohort: {META['training_n']} patients, {META['training_events']} events")
    st.write(f"Validation cohort: {META['validation_n']} patients, {META['validation_events']} events")

col_input, col_result = st.columns([1.3, 0.9], gap="large")

with col_input:
    st.subheader("Individual prediction")
    values = {}
    for f in features:
        label = feature_defs[f]["label_en"]
        help_text = feature_defs[f]["definition_zh"]
        values[f] = st.radio(label, options=[0, 1], format_func=lambda x: "No" if x == 0 else "Yes", horizontal=True, help=help_text)
    input_df = pd.DataFrame([values])

with col_result:
    st.subheader("Prediction result")
    result = predict_df(input_df)
    p = float(result.loc[0, "Predicted_probability"])
    score = int(result.loc[0, "Risk_burden_score"])
    pred_class = result.loc[0, "Predicted_class"]
    group = result.loc[0, "Risk_burden_group"]
    st.metric("Predicted risk", f"{p*100:.1f}%")
    st.metric("Predicted class", pred_class)
    st.metric("12-item risk burden score", f"{score}/12")
    st.metric("Risk burden group", group)
    st.progress(min(max(p, 0), 1))
    st.dataframe(result[["Predicted_probability", "Predicted_risk_percent", "Predicted_class", "Risk_burden_score", "Risk_burden_group"]], use_container_width=True)

st.divider()
st.subheader("Batch prediction")
st.write("Upload a CSV file containing the 12 binary variables. Missing variables will be filled as 0. Values >0 will be treated as Yes.")
file = st.file_uploader("Upload CSV", type=["csv"])
if file is not None:
    batch = pd.read_csv(file)
    batch_out = predict_df(batch)
    st.dataframe(batch_out, use_container_width=True)
    st.download_button("Download prediction results", batch_out.to_csv(index=False).encode("utf-8-sig"), "model3_batch_predictions.csv", "text/csv")
else:
    sample = pd.read_csv(BASE / "sample_input_model3.csv")
    st.caption("CSV template")
    st.dataframe(sample, use_container_width=True)
    st.download_button("Download CSV template", sample.to_csv(index=False).encode("utf-8-sig"), "sample_input_model3.csv", "text/csv")

st.caption("This calculator is intended for academic demonstration and clinical research support, not as a standalone clinical decision-making tool.")
