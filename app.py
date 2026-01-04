import streamlit as st
import pandas as pd
import numpy as np
import pickle

# -----------------------------
# Page configuration
# -----------------------------
st.set_page_config(
    page_title="Wine Quality Prediction",
    page_icon="🍷",
    layout="centered"
)

# -----------------------------
# Background Image + Dark Theme (CSS)
# -----------------------------
page_bg_img = """
<style>
[data-testid="stAppViewContainer"] {
    background-image: url("https://images.unsplash.com/photo-1510626176961-4b57d4fbad03");
    background-size: cover;
    background-position: center;
    background-repeat: no-repeat;
}

[data-testid="stHeader"] {
    background: rgba(0,0,0,0);
}

[data-testid="stSidebar"] {
    background-color: rgba(0, 0, 0, 0.95);
    color: white;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] span {
    color: white !important;
}
</style>
"""
st.markdown(page_bg_img, unsafe_allow_html=True)

# -----------------------------
# Title
# -----------------------------
st.markdown(
    "<h1 style='text-align: center; color: white;'>🍷 Wine Quality Prediction App</h1>",
    unsafe_allow_html=True
)
st.markdown(
    "<p style='text-align: center; color: #dddddd; font-size:18px;'>Predict wine quality using Machine Learning</p>",
    unsafe_allow_html=True
)

# -----------------------------
# Load saved model & scaler
# -----------------------------
@st.cache_resource
def load_model():
    scaler = pickle.load(open("scaler_model.sav", "rb"))
    model = pickle.load(open("finalized_RFmodel.sav", "rb"))
    return scaler, model

scaler, RF_model = load_model()

# -----------------------------
# Sidebar inputs
# -----------------------------
st.sidebar.header("🔧 Input Wine Features")

fixed_acidity = st.sidebar.number_input("Fixed Acidity", 0.0, value=7.4)
volatile_acidity = st.sidebar.number_input("Volatile Acidity", 0.0, value=0.7)
citric_acid = st.sidebar.number_input("Citric Acid", 0.0, value=0.0)
residual_sugar = st.sidebar.number_input("Residual Sugar (log)", 0.0, value=0.64)
chlorides = st.sidebar.number_input("Chlorides (log)", 0.0, value=0.9)
free_sulfur_dioxide = st.sidebar.number_input("Free Sulfur Dioxide (log)", 0.0, value=0.56)
total_sulfur_dioxide = st.sidebar.number_input("Total Sulfur Dioxide (log)", 0.0, value=4.5)
density = st.sidebar.number_input("Density", 0.0, value=1.0)
pH = st.sidebar.number_input("pH", 0.0, value=3.0)
sulphates = st.sidebar.number_input("Sulphates (log)", 0.0, value=1.9)
alcohol = st.sidebar.number_input("Alcohol", 0.0, value=10.0)

# -----------------------------
# Input dataframe
# -----------------------------
feature_names = [
    'fixed acidity', 'volatile acidity', 'citric acid', 'residual sugar',
    'chlorides', 'free sulfur dioxide', 'total sulfur dioxide',
    'density', 'pH', 'sulphates', 'alcohol'
]

input_data = pd.DataFrame([[ 
    fixed_acidity,
    volatile_acidity,
    citric_acid,
    residual_sugar,
    chlorides,
    free_sulfur_dioxide,
    total_sulfur_dioxide,
    density,
    pH,
    sulphates,
    alcohol
]], columns=feature_names)

st.subheader("📋 Input Data")
st.dataframe(input_data, use_container_width=True)

# -----------------------------
# Big Predict Button
# -----------------------------
st.markdown("<br>", unsafe_allow_html=True)

if st.button("🔮 PREDICT WINE QUALITY", use_container_width=True):
    input_scaled = scaler.transform(input_data)
    prediction = RF_model.predict(input_scaled)

    st.markdown(
        f"""
        <div style="
            background-color:#000000;
            padding:30px;
            border-radius:15px;
            text-align:center;
            box-shadow: 0px 0px 20px rgba(255,255,255,0.3);
        ">
            <h2 style="color:#ffcccb;">🍷 Predicted Wine Quality</h2>
            <h1 style="font-size:60px; color:#ffffff;">{round(prediction[0],2)}</h1>
        </div>
        """,
        unsafe_allow_html=True
    )

    if prediction[0] >= 7:
        st.success("⭐ High Quality Wine")
    elif prediction[0] >= 5:
        st.info("👍 Average Quality Wine")
    else:
        st.warning("⚠️ Low Quality Wine")

# -----------------------------
# Footer
# -----------------------------
st.markdown("---")
st.markdown(
    "<p style='text-align:center; color:#dddddd;'>Developed using Streamlit & Machine Learning</p>",
    unsafe_allow_html=True
)
