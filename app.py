import json
import joblib
import pandas as pd

from fastapi import FastAPI
from pydantic import BaseModel

# Create FastAPI application
app = FastAPI(title="Customer Churn Prediction API")

# Load the trained XGBoost model
model = joblib.load("xgboost_model.pkl")

# Load feature column names
with open("model_columns.json", "r") as file:
    model_columns = json.load(file)

print("Model loaded successfully!")
# Define customer input details
class Customer(BaseModel):
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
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
    MonthlyCharges: float
    TotalCharges: float
    # Home API endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to Customer Churn Prediction API!"
    }
# Customer churn prediction endpoint
@app.post("/predict")
def predict_churn(customer: Customer):

    # Convert customer details into a DataFrame
    input_data = pd.DataFrame([customer.model_dump()])

    # Convert TotalCharges into numeric format
    input_data["TotalCharges"] = pd.to_numeric(
        input_data["TotalCharges"], errors="coerce"
    ).fillna(0)

    # Convert categorical data into numerical data
    encoded_data = pd.get_dummies(
        input_data, drop_first=True, dtype=int
    )

    # Match the training feature columns
    encoded_data = encoded_data.reindex(
        columns=model_columns, fill_value=0
    )

    # Predict customer churn
    prediction = model.predict(encoded_data)[0]

    # Get churn probability
    probability = model.predict_proba(encoded_data)[0][1]

    # Return prediction result
    return {
        "prediction": "Churn" if int(prediction) == 1 else "No Churn",
        "churn_probability": round(float(probability), 2)
    }