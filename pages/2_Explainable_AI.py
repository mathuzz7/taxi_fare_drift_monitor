
import streamlit as st

st.set_page_config(
    page_title="Explainable AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 Explainable AI – SHAP Analysis")

st.write(
    "Understanding how different features influence "
    "the NYC Taxi Fare Prediction model."
)

st.divider()

# Feature importance
st.subheader("1. SHAP Feature Importance")

st.write(
    "This plot shows which features have the greatest "
    "overall influence on the model predictions."
)

st.image("images/shap_feature_importance.png", use_container_width=True)

st.divider()

# Beeswarm plot
st.subheader("2. SHAP Summary – Beeswarm Plot")

st.write(
    "This plot shows how individual feature values "
    "influence predicted taxi fares."
)

st.image("images/shap_beeswarm.png", use_container_width=True)

st.divider()

# Waterfall plot
st.subheader("3. SHAP Waterfall Plot")

st.write(
    "This plot explains how different features contribute "
    "to one individual fare prediction."
)

st.image("images/shap_waterfall.png", use_container_width=True)

st.divider()

st.info(
    "Trip distance is the most influential feature "
    "in the Ridge Regression model's fare predictions."
)
