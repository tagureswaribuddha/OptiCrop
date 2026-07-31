import streamlit as st
import pandas as pd
import joblib
import numpy as np
import os

# 1. Page Configuration
st.set_page_config(page_title="Opticrop - Smart Agriculture", layout="centered")
st.title("🌱 Opticrop: Intelligent Crop Recommendation")
st.write("Adjust the environmental factors below to discover the ideal crop recommendation.")

# 2. Secure Model Loading
@st.cache_resource
def load_resources():
    # Use your absolute path
    base_path = r"E:\Opticrop\5.Project Development Phase\src\models"
    
    rf = joblib.load(os.path.join(base_path, "model_rf.pkl"))
    lr = joblib.load(os.path.join(base_path, "model_lr.pkl"))
    kmeans = joblib.load(os.path.join(base_path, "model_kmeans.pkl"))
    encoder = joblib.load(os.path.join(base_path, "label_encoder.pkl"))
    
    # Safely load scaler if it exists
    scaler_path = os.path.join(base_path, "scaler.pkl")
    scaler = joblib.load(scaler_path) if os.path.exists(scaler_path) else None
        
    return rf, lr, kmeans, encoder, scaler

# Load models and ensure variables exist
rf_model, lr_model, kmeans_model, label_encoder, scaler = load_resources()

# 3. Sidebar Selection
st.sidebar.header("Model Settings")
model_choice = st.sidebar.selectbox("Choose Classification Model", ["Random Forest", "Logistic Regression"])

# 4. Input Sliders (Defined before use)
st.subheader("📊 Enter Environmental Metrics")
col1, col2 = st.columns(2)
with col1:
    n = st.slider("Nitrogen (N) content in soil", 0, 150, 90)
    p = st.slider("Phosphorus (P) content in soil", 5, 145, 42)
    k = st.slider("Potassium (K) content in soil", 5, 205, 43)
    ph = st.slider("Soil pH Value", 3.5, 10.0, 6.5, step=0.1)
with col2:
    temp = st.slider("Temperature (°C)", 10.0, 50.0, 22.0, step=0.1)
    humidity = st.slider("Relative Humidity (%)", 10.0, 100.0, 80.0, step=0.1)
    rainfall = st.slider("Rainfall (mm)", 20.0, 300.0, 200.0, step=0.1)

# 5. Prediction Logic
if st.button("🔮 Recommend Best Crop", type="primary"):
    # Create DataFrame
    input_data = np.array([[n, p, k, temp, humidity, ph, rainfall]])
    input_df = pd.DataFrame(input_data, columns=['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall'])
    
    # Scale input if a scaler was used during training
    if scaler is not None:
        input_df = scaler.transform(input_df)
    
    # Select Model
    selected_model = rf_model if "Random Forest" in model_choice else lr_model
    
    # Predict
    pred_encoded = selected_model.predict(input_df)[0]
    recommended_crop = label_encoder.inverse_transform([pred_encoded])[0]
    cluster_id = kmeans_model.predict(input_df)[0]
    
    # Display Results
    st.success(f"### 🎉 Recommended Crop: **{recommended_crop.upper()}**")
    st.info(f"🤖 **Model Used:** {model_choice} | 🎯 **Cluster Assignment:** Cluster #{cluster_id}")