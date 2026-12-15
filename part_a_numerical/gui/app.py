import streamlit as st
import pandas as pd
import joblib
import os
import sys
from sklearn.impute import SimpleImputer

# Make this GUI folder importable when the page is launched through the main app.
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
if CURRENT_DIR not in sys.path:
    sys.path.insert(0, CURRENT_DIR)

from model_comparison import render_model_comparison

try:
    st.set_page_config(page_title="Real Estate Price Prediction", layout="wide")
except st.errors.StreamlitAPIException:
    pass

PROJECT_ROOT = os.path.abspath(os.path.join(CURRENT_DIR, ".."))


def patch_imputer(obj):
    """Compatibility patch for models saved with scikit-learn 1.7.x."""
    if isinstance(obj, SimpleImputer):
        if not hasattr(obj, "_fill_dtype") and hasattr(obj, "statistics_"):
            obj._fill_dtype = obj.statistics_.dtype
    elif hasattr(obj, "steps"):
        for _, step in obj.steps:
            patch_imputer(step)
    elif hasattr(obj, "transformers_"):
        for _, transformer, _ in obj.transformers_:
            patch_imputer(transformer)


@st.cache_resource
def load_models():
    models = {}
    expected_files = {
        "linear_regression.joblib",
        "knn.joblib",
    }
    for root, _, files in os.walk(PROJECT_ROOT):
        for filename in files:
            if filename in expected_files:
                path = os.path.join(root, filename)
                loaded = joblib.load(path)
                patch_imputer(loaded)
                models[filename] = loaded
    return models


models = load_models()

st.title("Real Estate Price Prediction System")

if not models:
    st.error(f"No required .joblib models found inside: {PROJECT_ROOT}")
    st.stop()

# Keep the original prediction experience and add a separate comparison page.
prediction_tab, comparison_tab = st.tabs(["Price Prediction", "Model Comparison"])

with prediction_tab:
    st.markdown("Enter the property specifications below to get the estimated price.")
    st.sidebar.header("Model Settings")
    model_options = [name for name in ["linear_regression.joblib", "knn.joblib"] if name in models]
    selected_model_name = st.sidebar.selectbox("Select Model:", model_options)
    pipeline = models[selected_model_name]

    try:
        cat_encoder = pipeline.named_steps["preprocess"].named_transformers_["categorical"]
        cat_cols = [
            "Type", "Furnished", "Level", "Compound", "Payment_Option",
            "Delivery_Date", "Delivery_Term", "City"
        ]
        categories_dict = dict(zip(cat_cols, cat_encoder.categories_))
    except Exception as exc:
        st.error(f"Error reading pipeline structure: {exc}")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Location and Property Type")
        city = st.selectbox("City", options=categories_dict["City"], index=0)
        compound = st.selectbox("Compound", options=categories_dict["Compound"], index=0)
        prop_type = st.selectbox("Property Type", options=categories_dict["Type"])
        level = st.selectbox("Level", options=categories_dict["Level"])
        furnished = st.selectbox("Furnished Status", options=categories_dict["Furnished"])

    with col2:
        st.subheader("Area and Financial Details")
        area = st.number_input("Area (sqm)", min_value=20.0, max_value=5000.0, value=150.0, step=5.0)
        bedrooms = st.number_input("Bedrooms", min_value=0, max_value=20, value=3, step=1)
        bathrooms = st.number_input("Bathrooms", min_value=1, max_value=20, value=2, step=1)
        payment_option = st.selectbox("Payment Option", options=categories_dict["Payment_Option"])
        delivery_term = st.selectbox("Delivery Term", options=categories_dict["Delivery_Term"])
        delivery_date = st.selectbox("Delivery Date", options=categories_dict["Delivery_Date"])

    st.divider()
    if st.button("Calculate Estimated Price", type="primary", use_container_width=True):
        input_data = pd.DataFrame([{
            "Type": prop_type,
            "Bedrooms": bedrooms,
            "Bathrooms": bathrooms,
            "Area": area,
            "Furnished": furnished,
            "Level": level,
            "Compound": compound,
            "Payment_Option": payment_option,
            "Delivery_Date": delivery_date,
            "Delivery_Term": delivery_term,
            "City": city,
        }])
        try:
            prediction = float(pipeline.predict(input_data)[0])
            if prediction <= 0:
                st.warning(
                    "The model produced a non-positive estimate for these inputs "
                    f"({prediction:,.2f} EGP). This can happen with Linear Regression "
                    "on atypical inputs (e.g. very small area). Try another model "
                    "or adjust the inputs."
                )
            else:
                st.success(f"Estimated Property Price: {prediction:,.2f} EGP")
            with st.expander("View Input Details"):
                st.dataframe(input_data, use_container_width=True)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")

with comparison_tab:
    st.header("Model Comparison")
    st.caption("A fair comparison of the two trained regression models on the same held-out test set.")
    try:
        render_model_comparison(models, PROJECT_ROOT)
    except Exception as exc:
        st.error(f"Could not build the comparison report: {exc}")
        st.exception(exc)
