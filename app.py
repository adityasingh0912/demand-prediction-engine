import streamlit as st
import torch
from torchvision import models, transforms
from PIL import Image
import joblib
import pandas as pd
import numpy as np

# --- 1. Load Models (Cached so they only load once) ---
@st.cache_resource
def load_models():
    # Load XGBoost Regressor and Feature Names
    xgb_model = joblib.load('demand_model.joblib')
    feature_names = joblib.load('model_features.joblib')
    
    # Load ResNet50 Feature Extractor
    weights = models.ResNet50_Weights.DEFAULT
    resnet = models.resnet50(weights=weights)
    resnet = torch.nn.Sequential(*(list(resnet.children())[:-1]))
    resnet.eval()
    
    return xgb_model, feature_names, resnet

xgb_model, feature_names, resnet = load_models()

# --- 2. Image Preprocessing ---
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

# --- 3. UI ---
st.set_page_config(page_title="AI Demand Predictor", page_icon="📈")
st.title("📈 Product Demand Prediction Engine")
st.markdown("Upload a product design and set a price to predict total sales quantity.")

# Sidebar / Inputs
with st.sidebar:
    st.header("Product Details")
    uploaded_file = st.file_uploader("Upload Design Image (JPG/PNG)", type=["jpg", "jpeg", "png"])
    rate_input = st.number_input("Set Product Price (Rate)", min_value=100, max_value=5000, value=1295)
    predict_btn = st.button("Predict Demand", type="primary")

# --- 4. Prediction Logic ---
if uploaded_file is not None:
    # Show the image
    image = Image.open(uploaded_file).convert('RGB')
    st.image(image, caption="Uploaded Design", use_container_width=True)
    
    if predict_btn:
        with st.spinner("Extracting visual features and predicting demand..."):
            # 1. Extract Visual Features
            img_tensor = preprocess(image).unsqueeze(0)
            with torch.no_grad():
                visual_features = resnet(img_tensor).numpy().flatten()
            
            # 2. Build the final feature vector exactly as XGBoost expects it
            input_dict = {'median_rate': rate_input}
            for i, val in enumerate(visual_features):
                input_dict[f'img_feature_{i}'] = val
                
            input_df = pd.DataFrame([input_dict])
            
            # Ensure columns are in the exact same order as training
            input_df = input_df[feature_names]
            
            # 3. Predict
            prediction = xgb_model.predict(input_df)[0]
            
            # Display Results
            st.success("Prediction Complete!")
            st.metric(label="Predicted Sales Quantity", value=f"{int(prediction)} units")
            
            st.info("⚠️ Note: Prediction relies on a synthetic mapping layer due to missing primary keys in the provided image dataset. See README for architectural details.")