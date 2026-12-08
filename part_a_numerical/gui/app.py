import streamlit as st
import pandas as pd
import joblib
import os
from sklearn.impute import SimpleImputer

st.set_page_config(page_title="Real Estate Price Prediction", layout="wide")

CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))

def patch_imputer(obj):
    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
            obj._fill_dtype = obj.statistics_.dtype
    elif hasattr(obj, "steps"):
        for _, step in obj.steps:
            patch_imputer(step)
    elif hasattr(obj, "transformers_"):
        for _, trans, _ in obj.transformers_:
            patch_imputer(trans)

@st.cache_resource
def load_models():
    models = {}
    for root, dirs, files in os.walk(PROJECT_ROOT):
        for file in files:
            if file.endswith(".joblib"):
                model_path = os.path.join(root, file)
                loaded_model = joblib.load(model_path)
                patch_imputer(loaded_model)
                models[file] = loaded_model
    return models

models = load_models()

st.title("Real Estate Price Prediction System")
st.markdown("Enter the property specifications below to get the estimated price.")

if not models:
    st.error(f"No .joblib files found inside: {PROJECT_ROOT}")
    st.stop()

st.sidebar.header("Model Settings")
selected_model_name = st.sidebar.selectbox("Select Model File:", list(models.keys()))
pipeline = models[selected_model_name]

try:
    cat_encoder = pipeline.named_steps['preprocess'].named_transformers_['categorical']
    cat_cols = ['Type', 'Furnished', 'Level', 'Compound', 'Payment_Option', 'Delivery_Date', 'Delivery_Term', 'City']
    categories_dict = dict(zip(cat_cols, cat_encoder.categories_))
except Exception as e:
    st.error(f"Error reading pipeline structure: {e}")
    st.stop()

col1, col2 = st.columns(2)

with col1:
    st.subheader("Location and Property Type")
    city = st.selectbox("City", options=categories_dict['City'], index=0)
    compound = st.selectbox("Compound", options=categories_dict['Compound'], index=0)
    prop_type = st.selectbox("Property Type", options=categories_dict['Type'])
    level = st.selectbox("Level", options=categories_dict['Level'])
    furnished = st.selectbox("Furnished Status", options=categories_dict['Furnished'])

with col2:
    st.subheader("Area and Financial Details")
    area = st.number_input("Area (sqm)", min_value=20.0, max_value=5000.0, value=150.0, step=5.0)
    bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3, step=1)
    bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
    payment_option = st.selectbox("Payment Option", options=categories_dict['Payment_Option'])
    delivery_term = st.selectbox("Delivery Term", options=categories_dict['Delivery_Term'])
    delivery_date = st.selectbox("Delivery Date", options=categories_dict['Delivery_Date'])

st.divider()

if st.button("Calculate Estimated Price", type="primary", use_container_width=True):
    input_data = pd.DataFrame([{
        'Type': prop_type,
        'Bedrooms': bedrooms,
        'Bathrooms': bathrooms,
        'Area': area,
        'Furnished': furnished,
        'Level': level,
        'Compound': compound,
        'Payment_Option': payment_option,
        'Delivery_Date': delivery_date,
        'Delivery_Term': delivery_term,
        'City': city
    }])

    try:
        prediction = pipeline.predict(input_data)[0]
        st.success(f"Estimated Property Price: {prediction:,.2f} EGP")
        
        with st.expander("View Input Details"):
            st.dataframe(input_data)
    except Exception as e:
        st.error(f"Prediction error: {e}")