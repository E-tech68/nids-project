import joblib
import numpy as np
import pandas as pd
import streamlit as st
st.write("Machine learning model trained on the CIC-IDS2017 dataset to classify network traffic into BENIGN and Cyber Attacks.")
st.set_page_config(page_title="NIDS - Cyber Attack Detector", layout="wide")

st.title("Network Intrusion Detection System (NIDS)")
st.markdown(
    "CIC-IDS2017 dataset par trained ML model jo network traffic ko **BENIGN** "
    "aur **Cyber Attacks** mein classify karta hai."
)

@st.cache_resource
def load_artifact():
    return joblib.load("nids_best_model.pkl")

artifact = load_artifact()
model_name = artifact["model_name"]
model = artifact["model"]
label_encoder = artifact.get("label_encoder", None)
feature_columns = artifact["feature_columns"]

st.success(f"Loaded Model: **{model_name}** | Features: **{len(feature_columns)}**")

uploaded_file = st.file_uploader("CSV file upload karein", type=["csv"])

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file, low_memory=False)
    df.columns = df.columns.str.strip()

    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        st.error(f"Missing columns ({len(missing_cols)}): {missing_cols[:5]}")
    else:
        X = df[feature_columns].copy()
        X.replace([np.inf, -np.inf], np.nan, inplace=True)
        valid_mask = X.notna().all(axis=1)
        X_clean = X[valid_mask]

        if st.button("Run Prediction"):
            raw_preds = model.predict(X_clean)
            preds = label_encoder.inverse_transform(raw_preds) if label_encoder else raw_preds

            result_df = df.loc[valid_mask].copy()
            result_df["Predicted_Label"] = preds

            counts = pd.Series(preds).value_counts()
            col1, col2 = st.columns(2)
            with col1:
                st.dataframe(counts.rename("Count"))
            with col2:
                st.bar_chart(counts)

            st.dataframe(result_df[["Predicted_Label"] + feature_columns[:5]].head(20))

            st.download_button(
                "Download Results CSV",
                result_df.to_csv(index=False).encode("utf-8"),
                file_name="nids_predictions.csv",
                mime="text/csv",
            )
