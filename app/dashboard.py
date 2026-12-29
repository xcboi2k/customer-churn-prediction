
import streamlit as st
import pandas as pd
import joblib

from pathlib import Path


# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    page_icon="📊",
    layout="wide"
)


# ==================================================
# LOAD MODEL
# ==================================================

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_prediction_model.joblib"

@st.cache_resource
def load_model():
    artifact = joblib.load(MODEL_PATH)
    return artifact["model"], artifact["threshold"]

model, threshold = load_model()


# ==================================================
# PAGE HEADER
# ==================================================

st.title("Customer Churn Prediction")
st.caption("Machine Learning Dashboard | Logistic Regression")

st.markdown(
    """
    Predict whether a telecommunications customer is likely
    to discontinue their subscription based on their account
    information and subscribed services.
    """
)

st.divider()


# ==================================================
# CUSTOMER INPUT FORM
# ==================================================

st.subheader("Customer Information")

with st.form("customer_form"):

    col1, col2, col3 = st.columns(3)

    # ----------------------------------------------
    # CUSTOMER PROFILE
    # ----------------------------------------------

    with col1:
        st.markdown("#### Customer Profile")

        gender = st.selectbox(
            "Gender",
            ["Female", "Male"]
        )

        senior_citizen = st.selectbox(
            "Senior Citizen",
            [0, 1],
            format_func=lambda x: "Yes" if x == 1 else "No"
        )

        partner = st.selectbox(
            "Has Partner",
            ["Yes", "No"]
        )

        dependents = st.selectbox(
            "Has Dependents",
            ["Yes", "No"]
        )

        tenure = st.number_input(
            "Tenure (Months)",
            min_value=0,
            max_value=1000,
            value=12
        )

    # ----------------------------------------------
    # SUBSCRIPTION INFORMATION
    # ----------------------------------------------

    with col2:
        st.markdown("#### Subscription Information")

        phone_service = st.selectbox(
            "Phone Service",
            ["Yes", "No"]
        )

        multiple_lines = st.selectbox(
            "Multiple Lines",
            ["No", "Yes", "No phone service"]
        )

        internet_service = st.selectbox(
            "Internet Service",
            ["DSL", "Fiber optic", "No"]
        )

        contract = st.selectbox(
            "Contract",
            ["Month-to-month", "One year", "Two year"]
        )

        paperless_billing = st.selectbox(
            "Paperless Billing",
            ["Yes", "No"]
        )

        payment_method = st.selectbox(
            "Payment Method",
            [
                "Electronic check",
                "Mailed check",
                "Bank transfer (automatic)",
                "Credit card (automatic)"
            ]
        )

    # ----------------------------------------------
    # ADDITIONAL SERVICES
    # ----------------------------------------------

    with col3:
        st.markdown("#### Additional Services")

        online_security = st.selectbox(
            "Online Security",
            ["Yes", "No", "No internet service"]
        )

        online_backup = st.selectbox(
            "Online Backup",
            ["Yes", "No", "No internet service"]
        )

        device_protection = st.selectbox(
            "Device Protection",
            ["Yes", "No", "No internet service"]
        )

        tech_support = st.selectbox(
            "Tech Support",
            ["Yes", "No", "No internet service"]
        )

        streaming_tv = st.selectbox(
            "Streaming TV",
            ["Yes", "No", "No internet service"]
        )

        streaming_movies = st.selectbox(
            "Streaming Movies",
            ["Yes", "No", "No internet service"]
        )

    st.divider()

    
# ----------------------------------------------
# BILLING INFORMATION
# ----------------------------------------------

st.markdown("#### Billing Information")

billing_col1, billing_col2 = st.columns(2)

with billing_col1:
    monthly_charges = st.number_input(
        "Monthly Charges ($)",
        min_value=0.0,
        value=70.0,
        step=1.0
    )

with billing_col2:
    total_charges = monthly_charges * tenure

    st.metric(
        "Estimated Total Charges",
        f"${total_charges:,.2f}"
    )

    st.caption(
        f"${monthly_charges:.2f} × {tenure} months"
    )

# ----------------------------------------------
# PREDICTION BUTTON
# ----------------------------------------------

submitted = st.button(
    "Predict Customer Churn",
    use_container_width=True
)



# ==================================================
# PREDICTION
# ==================================================

if submitted:

    customer_data = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone_service,
        "MultipleLines": multiple_lines,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "OnlineBackup": online_backup,
        "DeviceProtection": device_protection,
        "TechSupport": tech_support,
        "StreamingTV": streaming_tv,
        "StreamingMovies": streaming_movies,
        "Contract": contract,
        "PaperlessBilling": paperless_billing,
        "PaymentMethod": payment_method,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges
    }])

    probability = float(
        model.predict_proba(customer_data)[0][1]
    )

    prediction = int(probability >= threshold)

    st.divider()
    st.subheader("Prediction Results")

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        if prediction == 1:
            st.error("Customer is predicted to churn")
            st.markdown("### 🔴 Churn Risk")
        else:
            st.success("Customer is predicted to stay")
            st.markdown("### 🟢 No Churn")

        st.metric(
            "Estimated Churn Probability",
            f"{probability * 100:.2f}%"
        )

    with result_col2:

        st.markdown("#### Probability Visualization")

        st.progress(probability)

        st.caption(
            f"Classification threshold: {threshold * 100:.0f}%"
        )

        st.caption(
            f"Model probability: {probability * 100:.2f}%"
        )

    # ----------------------------------------------
    # RISK CLASSIFICATION
    # ----------------------------------------------

    st.divider()

    st.markdown("#### Risk Assessment")

    if probability >= 0.70:
        st.error("High churn probability")

    elif probability >= threshold:
        st.warning("Customer flagged for churn risk")

    else:
        st.success("Low churn probability")

    st.info(
        """
        **Note:** This prediction is generated by a machine
        learning model. It represents an estimated probability,
        not a guarantee of future customer behavior.
        """
    )


# ==================================================
# SIDEBAR
# ==================================================

with st.sidebar:

    st.title("Model Information")

    st.markdown(
        """
        **Algorithm:** Logistic Regression

        **Dataset:** IBM Telco Customer Churn

        **Features:** 19

        **Processed Features:** 45

        **Classification Threshold:** {:.0%}
        """.format(threshold)
    )

    st.divider()

    st.markdown("### Model Performance")

    st.metric("Validation ROC-AUC", "0.8453")
    st.metric("Test ROC-AUC", "0.8448")
    st.metric("Test F1 Score", "0.6195")

    st.divider()

    st.caption(
        "Customer Churn Prediction | Machine Learning Portfolio Project"
    )
