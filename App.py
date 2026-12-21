
# ============================================================
# NYC TAXI FARE PREDICTION & DATA DRIFT MONITORING
# Main Streamlit Application
# ============================================================


# 1. IMPORT LIBRARIES
# ============================================================

import streamlit as st
import pandas as pd
import joblib

from pathlib import Path
from scipy.sparse import hstack, csr_matrix


# 2. PAGE CONFIGURATION
# ============================================================

# This must be the first Streamlit command.
# Only one page configuration is required.

st.set_page_config(
    page_title="NYC Taxi Fare Prediction",
    page_icon="🚕",
    layout="wide"
)


# 3. PROJECT DIRECTORY
# ============================================================

BASE_DIR = Path(__file__).resolve().parent


# 4. LOAD MODEL AND PREPROCESSING FILES
# ============================================================

@st.cache_resource
def load_artifacts():

    model = joblib.load(BASE_DIR / "model.joblib")

    encoder = joblib.load(BASE_DIR / "encoder.joblib")

    scaler = joblib.load(BASE_DIR / "scaler.joblib")

    return model, encoder, scaler


try:

    model, encoder, scaler = load_artifacts()

except Exception as e:

    st.error("Unable to load the model files.")

    st.write(
        "Check whether model.joblib, encoder.joblib "
        "and scaler.joblib are present in your project folder."
    )

    st.exception(e)

    st.stop()


# 5. FEATURE DEFINITIONS
# ============================================================

NUM = [
    "trip_distance",
    "passenger_count",
    "pickup_hour"
]

CAT = [
    "RatecodeID",
    "PULocationID",
    "DOLocationID",
    "pickup_dow",
    "is_weekend"
]


# 6. HELPER FUNCTIONS
# ============================================================

DAY_NAMES = {
    0: "Monday",
    1: "Tuesday",
    2: "Wednesday",
    3: "Thursday",
    4: "Friday",
    5: "Saturday",
    6: "Sunday"
}


def format_day(value):

    try:
        return DAY_NAMES.get(int(value), str(value))
    except (ValueError, TypeError):
        return str(value)


def format_weekend(value):

    if str(value) == "1":
        return "Yes"

    if str(value) == "0":
        return "No"

    return str(value)


# 7. DASHBOARD HEADER
# ============================================================

st.title("🚕 NYC Taxi Fare Prediction & Monitoring")

st.write(
    """
    An interactive machine learning dashboard for taxi fare
    prediction, model evaluation, explainable AI,
    data drift detection and performance monitoring.
    """
)

st.divider()


# 8. PROJECT OVERVIEW
# ============================================================

st.header("📊 Project Overview")

st.write(
    """
    This project uses NYC Yellow Taxi trip data from January 2019
    to develop a machine learning model for predicting taxi fares.

    It also demonstrates explainable AI, data drift monitoring
    and production model performance evaluation.
    """
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        label="Selected Model",
        value="Ridge Regression"
    )

with col2:

    st.metric(
        label="Production R² Score",
        value="0.9408"
    )

with col3:

    st.metric(
        label="Drift Classifier AUC",
        value="0.5475"
    )

st.info(
    "Use the sidebar to explore model evaluation, "
    "explainable AI, drift monitoring and performance alerts."
)

st.divider()


# 9. TAXI FARE PREDICTION
# ============================================================

st.header("💰 Taxi Fare Prediction")

st.write(
    "Enter the trip details below to estimate the taxi fare."
)


# 10. USER INPUT FORM
# ============================================================

with st.form("fare_prediction_form"):

    st.subheader("Trip Information")

    col1, col2 = st.columns(2)

    with col1:

        trip_distance = st.number_input(
            "Trip Distance (miles)",
            min_value=0.0,
            value=2.0,
            step=0.1
        )

        passenger_count = st.selectbox(
            "Passenger Count",
            [1, 2, 3, 4, 5, 6]
        )

        pickup_hour = st.slider(
            "Pickup Hour",
            min_value=0,
            max_value=23,
            value=12
        )

    with col2:

        ratecode = st.selectbox(
            "Rate Code",
            encoder.categories_[0].tolist()
        )

        pickup_location = st.selectbox(
            "Pickup Location ID",
            encoder.categories_[1].tolist()
        )

        dropoff_location = st.selectbox(
            "Drop-off Location ID",
            encoder.categories_[2].tolist()
        )

        pickup_day = st.selectbox(
            "Pickup Day of Week",
            encoder.categories_[3].tolist(),
            format_func=format_day
        )

        weekend = st.selectbox(
            "Is Weekend?",
            encoder.categories_[4].tolist(),
            format_func=format_weekend
        )

    predict_button = st.form_submit_button(
        "Predict Taxi Fare",
        use_container_width=True
    )


# 11. PREDICTION
# ============================================================

if predict_button:

    try:

        # Create numerical input
        numerical_data = pd.DataFrame({

            "trip_distance": [trip_distance],

            "passenger_count": [passenger_count],

            "pickup_hour": [pickup_hour]

        })

        # Create categorical input
        categorical_data = pd.DataFrame({

            "RatecodeID": [ratecode],

            "PULocationID": [pickup_location],

            "DOLocationID": [dropoff_location],

            "pickup_dow": [pickup_day],

            "is_weekend": [weekend]

        })

        # Apply saved numerical preprocessing
        numerical_scaled = scaler.transform(
            numerical_data[NUM]
        )

        # Apply saved categorical preprocessing
        categorical_encoded = encoder.transform(
            categorical_data[CAT]
        )

        # Combine numerical and categorical features
        final_input = hstack([

            csr_matrix(numerical_scaled),

            categorical_encoded

        ]).tocsr()

        # Check feature compatibility
        if final_input.shape[1] != model.n_features_in_:

            raise ValueError(
                "Input feature count does not match the trained model. "
                "Check the model and preprocessing artifacts."
            )

        # Generate prediction
        prediction = model.predict(final_input)[0]

        st.divider()

        st.subheader("🎯 Prediction Result")

        if prediction >= 0:

            st.success(
                f"Estimated Taxi Fare: ${prediction:.2f}"
            )

        else:

            st.warning(
                f"The model returned a negative estimate: "
                f"${prediction:.2f}. This is not a realistic fare."
            )

        st.caption(
            "Note: This is an estimated fare generated by "
            "the trained machine learning model, not an official fare."
        )

    except Exception as e:

        st.error("Unable to generate the taxi fare prediction.")

        st.exception(e)


# 12. FOOTER
# ============================================================

st.divider()

st.caption(
    "NYC Taxi Fare Prediction & Data Drift Monitoring | "
    "Machine Learning Portfolio Project"
)
