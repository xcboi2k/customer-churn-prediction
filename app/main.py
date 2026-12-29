
from pathlib import Path

import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel, Field


# --------------------------------------------------
# LOAD MODEL
# --------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "churn_prediction_model.joblib"

saved_artifact = joblib.load(MODEL_PATH)

model = saved_artifact["model"]
threshold = saved_artifact["threshold"]


# --------------------------------------------------
# INITIALIZE API
# --------------------------------------------------

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict customer churn using a trained machine learning model.",
    version="1.0.0"
)


# --------------------------------------------------
# INPUT SCHEMA
# --------------------------------------------------

class CustomerData(BaseModel):
    gender: str
    SeniorCitizen: int = Field(ge=0, le=1)
    Partner: str
    Dependents: str
    tenure: int = Field(ge=0, le=1000)
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


# --------------------------------------------------
# HEALTH CHECK
# --------------------------------------------------

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


# --------------------------------------------------
# PREDICTION ENDPOINT
# --------------------------------------------------

@app.post("/predict")
def predict_churn(customer: CustomerData):

    customer_data = pd.DataFrame(
        [customer.model_dump()]
    )

    probability = float(
        model.predict_proba(customer_data)[0][1]
    )

    prediction = int(probability >= threshold)

    return {
        "prediction": prediction,
        "churn_label": (
            "Churn" if prediction == 1 else "No Churn"
        ),
        "churn_probability": round(probability, 4),
        "threshold": round(float(threshold), 2)
    }
