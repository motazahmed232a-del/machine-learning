"""Streamlit GUI for the numerical, image, and text classifiers/regressors."""
from __future__ import annotations

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_models import clean_text, color_histogram, make_car_features  # noqa: E402

st.set_page_config(page_title="Machine Learning Project", page_icon="🌼", layout="centered")
st.title("Machine Learning Project")
st.caption("Try the project's car price, flower image, and SMS classification models.")


@st.cache_resource
def load_artifacts():
    paths = {name: MODEL_DIR / f"{name}.joblib" for name in ("numerical", "images", "text")}
    missing = [str(path.relative_to(ROOT)) for path in paths.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Saved model files are missing: " + ", ".join(missing) +
            ". Run `python gui/train_models.py` from the repository root first."
        )
    return {name: joblib.load(path) for name, path in paths.items()}


try:
    artifacts = load_artifacts()
except Exception as exc:
    st.error(str(exc))
    st.stop()

car_tab, image_tab, text_tab = st.tabs(["Car price", "Flower image", "SMS text"])

with car_tab:
    st.subheader("Estimate a sports car price")
    numeric = artifacts["numerical"]
    with st.form("car_form"):
        col1, col2 = st.columns(2)
        with col1:
            make = st.selectbox("Car make", numeric["makes"])
            year = st.number_input("Year", min_value=1900, max_value=2100, value=2022, step=1)
            engine_size = st.number_input("Engine size (L)", min_value=0.0, value=float(numeric["medians"]["Engine Size (L)"]), step=0.1)
            horsepower = st.number_input("Horsepower", min_value=0.0, value=float(numeric["medians"]["Horsepower"]), step=1.0)
        with col2:
            model_name = st.selectbox("Car model", numeric["models"])
            engine_type = st.selectbox("Engine type", ["Standard", "Electric", "Hybrid"])
            torque = st.number_input("Torque (lb-ft)", min_value=0.0, value=float(numeric["medians"]["Torque (lb-ft)"]), step=1.0)
            acceleration = st.number_input("0–60 time (seconds)", min_value=0.0, value=float(numeric["medians"]["0-60 MPH Time (seconds)"]), step=0.1)
        selected_model = st.selectbox(
            "Regression model",
            [
                "Linear Regression (scikit-learn)",
                "KNN Regressor",
                "Linear Regression (NumPy)",
            ],
        )
        submitted = st.form_submit_button("Predict price", type="primary")

    if submitted:
        try:
            engine_code = {"Standard": 0, "Electric": 1, "Hybrid": 2}[engine_type]
            row = pd.DataFrame([{
                "Car Make": make, "Car Model": model_name, "Year": year,
                "Engine Size (L)": 0.0 if engine_code == 1 else engine_size,
                "Horsepower": horsepower, "Torque (lb-ft)": torque,
                "0-60 MPH Time (seconds)": acceleration, "Engine Type": engine_code,
            }])
            features = make_car_features(row, numeric["feature_names"])
            scaled = numeric["scaler"].transform(features)
            if selected_model == "Linear Regression (NumPy)":
                scaled_with_intercept = np.column_stack((np.ones(scaled.shape[0]), scaled))
                prediction = float((scaled_with_intercept @ numeric["numpy_weights"])[0, 0])
            else:
                key = "linear_regression" if selected_model.startswith("Linear Regression") else "knn_regressor"
                prediction = float(numeric[key].predict(scaled)[0])
            st.success(f"Estimated price: **${prediction:,.0f} USD**")
            if selected_model == "KNN Regressor":
                st.caption(f"KNN uses k = {numeric['knn_k']} (selected on validation data).")
        except Exception as exc:
            st.error(f"Could not make prediction: {exc}")

with image_tab:
    st.subheader("Classify a flower image")
    uploaded = st.file_uploader("Upload a JPG, PNG, or JPEG image", type=["jpg", "jpeg", "png"])
    image_model_name = st.selectbox("Image model", ["Logistic Regression", "KNN Classifier"])
    if uploaded is not None:
        try:
            image = Image.open(uploaded).convert("RGB")
            st.image(image, caption=uploaded.name, width=320)
            if st.button("Classify image", type="primary"):
                artifact = artifacts["images"]
                features = color_histogram(image).reshape(1, -1)
                scaled = artifact["scaler"].transform(features)
                key = "logistic_regression" if image_model_name == "Logistic Regression" else "knn_classifier"
                result = artifact[key].predict(scaled)[0]
                st.success(f"Predicted flower: **{result}**")
        except Exception as exc:
            st.error(f"Could not read or classify the image: {exc}")

with text_tab:
    st.subheader("Classify an SMS message")
    message = st.text_area("Message", height=180, placeholder="Type or paste a message here…")
    text_model_name = st.selectbox("Text model", ["Logistic Regression", "Linear SVM"])
    if st.button("Classify message", type="primary"):
        if not message.strip():
            st.info("Enter a message first.")
        else:
            artifact = artifacts["text"]
            features = artifact["vectorizer"].transform([clean_text(message)])
            key = "logistic_regression" if text_model_name == "Logistic Regression" else "linear_svm"
            label = int(artifact[key].predict(features)[0])
            if label == 1:
                st.error("Prediction: **spam**")
            else:
                st.success("Prediction: **ham**")
