
import streamlit as st

# Page configuration
st.set_page_config(
    page_title="Model Evaluation",
    page_icon="📊",
    layout="wide"
)

# Page title
st.title("📊 Model Evaluation")
st.write("Performance evaluation of the NYC Taxi Fare Prediction model.")

st.divider()

# Production model metrics
st.subheader("Production Model Performance")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("MAE", "1.4941")

with col2:
    st.metric("RMSE", "2.4416")

with col3:
    st.metric("R² Score", "0.9408")

st.divider()

# Metric explanations
st.subheader("Understanding the Evaluation Metrics")

st.markdown("""
**1. Mean Absolute Error (MAE)**

The average absolute difference between the actual taxi fares
and the predicted taxi fares. Lower values indicate better performance.

**2. Root Mean Squared Error (RMSE)**

Measures prediction errors while giving greater weight to larger errors.
Lower values indicate better performance.

**3. R² Score**

Measures how much variation in taxi fares is explained by the model.
A value closer to 1 indicates better explanatory performance.
""")

st.divider()

st.success(
    "The Ridge Regression model achieved an R² score of 0.9408 "
    "on the production dataset."
)
