import streamlit as st
import joblib
import numpy as np
import pandas as pd
from tensorflow.keras.models import load_model
from PIL import Image
import cv2

# Load models
@st.cache_resource
def load_ml_models():
    models = {
        'Decision Tree': joblib.load('models/Decision_Tree.joblib'),
        'Random Forest': joblib.load('models/Random_Forest.joblib'),
        'K-Nearest Neighbors': joblib.load('models/K-Nearest_Neighbors.joblib'),
        'XGBoost': joblib.load('models/XGBoost.joblib'),
        'CatBoost': joblib.load('models/CatBoost.joblib')
    }
    return models

@st.cache_resource
def load_dl_models():
    models = {
        'NonVSVeryMild': load_model('models/model_NonVSVeryMild.h5'),
        'NonVSMild': load_model('models/model_NonVSMild.h5'),
        'NonVSModerate': load_model('models/model_NonVSModerate.h5'),
        'VeryMildVSMild': load_model('models/model_VeryMildVSMild.h5'),
        'VeryMildVSModerate': load_model('models/model_VeryMildVSModerate.h5'),
        'MildVSModerate': load_model('models/model_MildVSModerate.h5')
    }
    return models

# Preprocessing functions
def preprocess_image(image):
    img = np.array(image.convert('L'))  # Convert to grayscale
    img = cv2.resize(img, (224, 224))
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(7,7))
    img = clahe.apply(img)
    img = cv2.normalize(img, None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX, dtype=cv2.CV_32F)
    return np.expand_dims(img, axis=(0, -1))  # Add batch and channel dimensions

def predict_with_thresholds(img_array, dl_models):
    confidences = {
        'NonVSVeryMild': 0.9264,
        'NonVSMild': 0.9684,
        'NonVSModerate': 0.9947,
        'VeryMildVSMild': 0.9449,
        'VeryMildVSModerate': 0.9952,
        'MildVSModerate': 0.9820
    }
    
    predictions = {
        'NonVSVeryMild': float(dl_models['NonVSVeryMild'].predict(img_array)),
        'NonVSMild': float(dl_models['NonVSMild'].predict(img_array)),
        'NonVSModerate': float(dl_models['NonVSModerate'].predict(img_array)),
        'VeryMildVSMild': float(dl_models['VeryMildVSMild'].predict(img_array)),
        'VeryMildVSModerate': float(dl_models['VeryMildVSModerate'].predict(img_array)),
        'MildVSModerate': float(dl_models['MildVSModerate'].predict(img_array))
    }
    
    predictionProbabilities = [0, 0, 0, 0]
    predictionProbabilities[0] = ((predictions['NonVSVeryMild'] * confidences['NonVSVeryMild']) + 
                                (predictions['NonVSMild'] * confidences['NonVSMild']) + 
                                (predictions['NonVSModerate'] * confidences['NonVSModerate'])) / 3
    predictionProbabilities[1] = (((1 - predictions['NonVSVeryMild']) * confidences['NonVSVeryMild']) + 
                                (predictions['VeryMildVSMild'] * confidences['VeryMildVSMild']) + 
                                (predictions['VeryMildVSModerate'] * confidences['VeryMildVSModerate'])) / 3
    predictionProbabilities[2] = (((1 - predictions['NonVSMild']) * confidences['NonVSMild']) + 
                                ((1 - predictions['VeryMildVSMild']) * confidences['VeryMildVSMild']) + 
                                (predictions['MildVSModerate'] * confidences['MildVSModerate'])) / 3
    predictionProbabilities[3] = (((1 - predictions['NonVSModerate']) * confidences['NonVSModerate']) + 
                                ((1 - predictions['VeryMildVSModerate']) * confidences['VeryMildVSModerate']) + 
                                ((1 - predictions['MildVSModerate']) * confidences['MildVSModerate'])) / 3

    maxProb = np.argmax(predictionProbabilities)
    if predictionProbabilities[maxProb] >= 0.8:
        return maxProb
    else:
        return 4

import streamlit as st
from PIL import Image

# Page Configuration
st.set_page_config(page_title="Alzheimer's Prediction", layout="wide", page_icon="🧠")

# Custom CSS - Everything in Light Blue Theme (No Red / No Gray)
st.markdown("""
    <style>
        .stApp {
            background-color: #0A0F1C;
            color: #4A9FFF;
        }
        
        h1, h2, h3, .stSubheader {
            color: #4A9FFF !important;
        }
        
        /* Tabs */
        .stTabs [data-baseweb="tab-list"] {
            background-color: #0F172A;
        }
        .stTabs [data-baseweb="tab"] {
            color: #60A5FA;
        }
        .stTabs [data-baseweb="tab"][aria-selected="true"] {
            color: #93C5FD;
            border-bottom: 3px solid #93C5FD;
        }
        
        /* Expanders */
        .stExpander {
            background-color: #0F172A;
            border: 1px solid #1E3A8A;
        }
        .stExpander header {
            color: #4A9FFF;
        }
        
        /* Buttons */
        .stButton button {
            background-color: #1E40AF;
            color: #BAE6FD;
            height: 50px;
            font-size: 16px;
        }
        .stButton button:hover {
            background-color: #3B82F6;
        }
        
        /* Inputs */
        .stTextInput input, .stNumberInput input, .stSelectbox select {
            background-color: #1E2937;
            color: #BAE6FD;
            border: 1px solid #334155;
        }
        
        label {
            color: #4A9FFF !important;
        }
        
        /* Prediction Result - All Blue Theme */
        .stSuccess, .stError {
            background-color: #1E3A8A;
            color: #93C5FD !important;
            border-left: 6px solid #4A9FFF;
            border-radius: 8px;
        }
        
        /* Metric (Probability) */
        .stMetric {
            background-color: #1E3A8A;
            color: #93C5FD !important;
            border: 1px solid #4A9FFF;
            border-radius: 10px;
            padding: 15px;
        }
        .stMetric label {
            color: #BAE6FD !important;
        }
    </style>
""", unsafe_allow_html=True)

# Main Title
st.title("🧠 Alzheimer's Disease Prediction System")

tab1, tab2 = st.tabs(["📋 Clinical Data Prediction", "🧪 MRI Image Prediction"])

with tab1:
    st.header("Clinical Data Prediction")
    
    ml_models = load_ml_models()
    model_choice = st.selectbox("Select Model", list(ml_models.keys()))

    st.subheader("Patient Clinical Data")

    with st.expander("👤 Demographic Information", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            age = st.number_input("Age", min_value=20, max_value=100, value=65)
            gender = st.selectbox("Gender", ["Male", "Female"])
        with col2:
            ethnicity = st.selectbox("Ethnicity", ["Caucasian", "African American", "Asian", "Other"])
            education = st.selectbox("Education Level", ["None", "High School", "Bachelor's", "Higher"])
        with col3:
            bmi = st.number_input("BMI", min_value=15.0, max_value=50.0, value=25.0)

    with st.expander("🏃 Lifestyle Factors", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            smoking = st.selectbox("Smoking", ["No", "Yes"])
            alcohol = st.number_input("Alcohol Consumption", min_value=0, max_value=20, value=0)
        with col2:
            physical_activity = st.number_input("Physical Activity (0-10)", min_value=0, max_value=10, value=5)
            diet_quality = st.number_input("Diet Quality (1-10)", min_value=1, max_value=10, value=5)
        with col3:
            sleep_quality = st.number_input("Sleep Quality (1-10)", min_value=1, max_value=10, value=5)

    with st.expander("🩺 Medical History", expanded=False):
        col1, col2, col3 = st.columns(3)
        with col1:
            family_history = st.selectbox("Family History of Alzheimer's", ["No", "Yes"])
            cardiovascular = st.selectbox("Cardiovascular Disease", ["No", "Yes"])
            diabetes = st.selectbox("Diabetes", ["No", "Yes"])
        with col2:
            depression = st.selectbox("Depression", ["No", "Yes"])
            head_injury = st.selectbox("Head Injury", ["No", "Yes"])
            hypertension = st.selectbox("Hypertension", ["No", "Yes"])
        with col3:
            systolic_bp = st.number_input("Systolic BP", min_value=80, max_value=200, value=120)
            diastolic_bp = st.number_input("Diastolic BP", min_value=50, max_value=120, value=80)

    with st.expander("🧪 Laboratory Results", expanded=False):
        col1, col2 = st.columns(2)
        with col1:
            cholesterol_total = st.number_input("Total Cholesterol", min_value=100, max_value=400, value=200)
            cholesterol_ldl = st.number_input("LDL Cholesterol", min_value=50, max_value=300, value=100)
        with col2:
            cholesterol_hdl = st.number_input("HDL Cholesterol", min_value=20, max_value=100, value=50)
            cholesterol_trig = st.number_input("Triglycerides", min_value=50, max_value=500, value=150)

    with st.expander("🧠 Cognitive and Functional Assessment", expanded=True):
        col1, col2, col3 = st.columns(3)
        with col1:
            mmse = st.number_input("MMSE Score (0-30)", min_value=0, max_value=30, value=25)
        with col2:
            functional_assessment = st.number_input("Functional Assessment Score", min_value=0, max_value=100, value=75)
        with col3:
            adl = st.number_input("ADL Score", min_value=0, max_value=100, value=80)

    # Feature Processing
    gender_code = 1 if gender == "Female" else 0
    ethnicity_codes = {"Caucasian": 0, "African American": 1, "Asian": 2, "Other": 3}
    education_codes = {"None": 0, "High School": 1, "Bachelor's": 2, "Higher": 3}
    yes_no_codes = {"No": 0, "Yes": 1}

    features = [
        age, gender_code, ethnicity_codes[ethnicity], education_codes[education], bmi,
        yes_no_codes[smoking], alcohol, physical_activity, diet_quality, sleep_quality,
        yes_no_codes[family_history], yes_no_codes[cardiovascular], yes_no_codes[diabetes],
        yes_no_codes[depression], yes_no_codes[head_injury], yes_no_codes[hypertension],
        systolic_bp, diastolic_bp, cholesterol_total, cholesterol_ldl, cholesterol_hdl,
        cholesterol_trig, mmse, functional_assessment, yes_no_codes["No"],
        yes_no_codes["No"], adl, yes_no_codes["No"], yes_no_codes["No"],
        yes_no_codes["No"], yes_no_codes["No"], yes_no_codes["No"]
    ]

    if st.button("🔍 Predict Diagnosis (Clinical Data)", type="primary", use_container_width=True):
        model = ml_models[model_choice]
        prediction = model.predict([features])[0]
        probability = model.predict_proba([features])[0][1] if hasattr(model, "predict_proba") else None

        st.subheader("Prediction Result")
        
        if prediction == 1:
            st.error("**Predicted Diagnosis: Alzheimer's Disease (Positive)**")
        else:
            st.success("**Predicted Diagnosis: No Alzheimer's Disease (Negative)**")
        
        if probability is not None:
            st.metric("Probability of Alzheimer's", f"{probability:.2%}")

with tab2:
    st.header("MRI Image Prediction")
    uploaded_file = st.file_uploader("Upload MRI Image", type=["jpg", "jpeg", "png"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded MRI Image", use_column_width=True)
        
        if st.button("🔬 Analyze MRI Image", type="primary", use_container_width=True):
            dl_models = load_dl_models()
            processed_img = preprocess_image(image)
            prediction = predict_with_thresholds(processed_img, dl_models)
            
            diagnosis_map = {
                0: "NonDemented",
                1: "VeryMildDemented",
                2: "MildDemented",
                3: "ModerateDemented",
                4: "Unsure (Inconclusive)"
            }
            
            st.subheader("MRI Analysis Result")
            if prediction == 0:
                st.success(f"**Diagnosis: {diagnosis_map[prediction]}**")
            elif prediction in [1, 2, 3]:
                st.error(f"**Diagnosis: {diagnosis_map[prediction]}**")
            else:
                st.warning(f"**Diagnosis: {diagnosis_map[prediction]}**")
