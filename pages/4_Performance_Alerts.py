
import streamlit as st

st.set_page_config(page_title="Performance Alerts", layout="wide")

st.title("Performance Alerts")
st.write("Monitoring model performance using production dataset metrics.")

# Production model metrics
mae = 1.4941
rmse = 2.4416
r2 = 0.9408

st.subheader("Production Model Performance")

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.4f}")
col2.metric("RMSE", f"{rmse:.4f}")
col3.metric("R² Score", f"{r2:.4f}")

# Project-defined alert thresholds
MAE_LIMIT = 2.0
RMSE_LIMIT = 3.0
R2_LIMIT = 0.90

st.subheader("Performance Status")

alerts = []

if mae > MAE_LIMIT:
    alerts.append("MAE is above the acceptable threshold.")

if rmse > RMSE_LIMIT:
    alerts.append("RMSE is above the acceptable threshold.")

if r2 < R2_LIMIT:
    alerts.append("R² score is below the acceptable threshold.")

if alerts:
    st.warning("Performance Alert: Model performance needs attention.")
    for alert in alerts:
        st.write("⚠️", alert)
else:
    st.success("Model performance is within the defined thresholds.")

st.subheader("Alert Thresholds")

st.write(f"- MAE should be less than or equal to {MAE_LIMIT}")
st.write(f"- RMSE should be less than or equal to {RMSE_LIMIT}")
st.write(f"- R² Score should be greater than or equal to {R2_LIMIT}")

st.caption(
    "Note: These are project-defined demonstration thresholds, "
    "not universal industry standards. Alerts are based on the "
    "offline production dataset used in this project."
)
