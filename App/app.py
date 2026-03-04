# Libraries
import os
import streamlit as st
import joblib as jbl
import matplotlib.pyplot as plt
from keras.models import load_model

# Page Configuration
st.set_page_config(
    layout='centered',
    initial_sidebar_state='collapsed'
)

st.title("EduPerformance")
st.subheader("Student Performance Prediction with Neural Networks")

# Paths
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "Model", "model.keras")
SCALER_PATH = os.path.join(BASE_DIR, "Model", "scaler.joblib")
PLOT_PATH = os.path.join(BASE_DIR, "Model", "actual_vs_predicted.png")

@st.cache_resource
def load_artifacts():
    model = load_model(MODEL_PATH)
    scaler = jbl.load(SCALER_PATH)
    return model, scaler

try:
    model, scaler = load_artifacts()

    st.markdown("### Predict Performance Index")
    col1, col2, col3 = st.columns(3)
    with col1:
        hours = st.slider("Hours Studied", 1, 10, 7)
        prev_scores = st.slider("Previous Scores", 0, 100, 75)
    with col2:
        extracurricular = st.selectbox("Extracurricular Activities", ["Yes", "No"], index=1)
        sleep = st.slider("Sleep Hours", 1, 10, 7)
    with col3:
        papers = st.slider("Sample Papers Practiced", 0, 10, 5)

    # Encode: Yes=0, No=1
    ext_val = 1 if extracurricular == "No" else 0
    x_input = [[hours, prev_scores, ext_val, sleep, papers]]
    x_scaled = scaler.transform(x_input)
    pred = model.predict(x_scaled, verbose=0)[0][0]

    st.success(f"**Predicted Performance Index: {pred:.2f}**")

    st.markdown("---")
    st.markdown("### Model Performance")
    if os.path.exists(PLOT_PATH):
        st.image(PLOT_PATH, caption="Actual vs Predicted Performance on Test Set")
except FileNotFoundError as e:
    st.error(f"Model not found. Run `python run_training.py` first to train and save the model.")
except Exception as e:
    st.error(f"Error loading model: {e}")