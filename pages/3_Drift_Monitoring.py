
import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Drift Monitoring",
    page_icon="📉",
    layout="wide"
)

st.title("📉 Data Drift Monitoring")
st.write(
    "Monitoring changes in production data compared "
    "with the reference dataset."
)

st.divider()

# Numerical drift results
st.header("1. Numerical Feature Drift")

numerical_data = pd.DataFrame({
    "Feature": [
        "trip_distance",
        "passenger_count",
        "pickup_hour"
    ],
    "KS Statistic": [
        0.01314,
        0.01142,
        0.02272
    ],
    "P-Value": [
        3.530582e-04,
        2.922203e-03,
        1.213832e-11
    ],
    "Wasserstein Distance": [
        0.112672,
        0.027231,
        0.271817
    ],
    "Drift Detected": [
        "Yes",
        "Yes",
        "Yes"
    ]
})

st.dataframe(numerical_data, use_container_width=True)

st.info(
    "All three numerical features show statistically "
    "significant distribution differences at the 5% level."
)

st.divider()

# Categorical drift results
st.header("2. Categorical Feature Drift")

categorical_data = pd.DataFrame({
    "Feature": [
        "RatecodeID",
        "PULocationID",
        "DOLocationID",
        "pickup_dow",
        "is_weekend"
    ],
    "Cramér's V": [
        0.0107,
        0.0488,
        0.0528,
        0.1434,
        0.0787
    ],
    "Drift Detected": [
        "No",
        "No",
        "Yes",
        "Yes",
        "Yes"
    ]
})

st.dataframe(categorical_data, use_container_width=True)

st.caption(
    "Categorical drift classification uses the Cramér's V "
    "threshold of 0.05 applied in the monitoring analysis."
)

st.divider()

st.header("3. Wasserstein distances")
numerical_drift = pd.DataFrame({
    "Feature": [
        "trip_distance",
        "passenger_count",
        "pickup_hour"
    ],
    "KS Statistic": [
        0.01314,
        0.01142,
        0.02272
    ],
    "P-value": [
        3.530582e-04,
        2.922203e-03,
        1.213832e-11
    ],
    "Wasserstein Distance": [
        0.112672,
        0.027231,
        0.271817
    ],
    "Drift Detected": [
        "Yes",
        "Yes",
        "Yes"
    ]
})

st.dataframe(numerical_drift, use_container_width=True)

# ML drift classifier
st.header("4. ML-Based Drift Detection")

st.metric(
    "Drift Classifier ROC-AUC",
    "0.5475"
)

st.write(
    "The ROC-AUC indicates that the classifier has weak "
    "ability to distinguish reference records from production records."
)

st.divider()

# Overall summary
st.header("5. Overall Drift Summary")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Numerical Features with Drift", "3 / 3")

with col2:
    st.metric("Categorical Features with Drift", "3 / 5")

with col3:
    st.metric("Drift Classifier AUC", "0.5475")

st.warning(
    "Distribution changes were detected in several features. "
    "These findings should be monitored, but do not automatically "
    "indicate that model performance has deteriorated."
)
