import pandas as pd
import numpy as np
import mlflow
from mlflow import MlflowClient
from mlflow.entities import SpanType
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from xgboost import XGBClassifier

mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment(experiment_id="1")

# Load the customer churn dataset
df = pd.read_csv("data/WA_Fn-UseC_-Telco-Customer-Churn.csv")
# Display first 5 rows
print(df.head())
# Display dataset information
print(df.info())
# Display number of rows and columns
print("Dataset shape:", df.shape)
# Check missing values
print("\nMissing Values:")
print(df.isnull().sum())
# Check duplicate records
print("\nDuplicate Rows:")
print(df.duplicated().sum())
# Check customer churn distribution
print("\nChurn Distribution:")
print(df["Churn"].value_counts())
# Convert TotalCharges from text to numeric
df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
# Check missing values after conversion
print("\nMissing TotalCharges after conversion:")
print(df["TotalCharges"].isnull().sum())
# Display rows with missing TotalCharges
print(df[df["TotalCharges"].isnull()][["tenure", "TotalCharges", "Churn"]])
# Replace missing TotalCharges with 0
df["TotalCharges"] = df["TotalCharges"].fillna(0)
# Check missing values again
print("\nMissing values after cleaning:")
print(df.isnull().sum())
# Check TotalCharges data type
print("\nTotalCharges data type:")
print(df["TotalCharges"].dtype)
# Remove unnecessary customerID column
df = df.drop("customerID", axis=1)
# Display remaining columns
print("\nColumns after removing customerID:")
print(df.columns)
# Display final dataset shape
print("\nFinal dataset shape:", df.shape)
# Convert categorical columns into numerical columns
df = pd.get_dummies(df, drop_first=True, dtype=int)
# Display converted dataset
print("\nDataset after encoding:")
print(df.head())
# Display final columns
print("\nFinal columns:")
print(df.columns.tolist())
# Check final dataset shape
print("\nFinal dataset shape:", df.shape)
# Separate features and target
X = df.drop("Churn_Yes", axis=1)
y = df["Churn_Yes"]
# Save feature columns for API prediction
import json

with open("model_columns.json", "w") as file:
    json.dump(X.columns.tolist(), file)

print("Model feature columns saved successfully!")
# Display shapes
print("\nFeatures shape:", X.shape)
print("Target shape:", y.shape)
# Display target values
print("\nTarget values:")
print(y.value_counts())
# Split dataset into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
# Display dataset sizes
print("\nTraining data shape:", X_train.shape)
print("Testing data shape:", X_test.shape)
print("Training target shape:", y_train.shape)
print("Testing target shape:", y_test.shape)
# Create Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
# Train the model
model.fit(X_train, y_train)
# Make predictions
y_pred = model.predict(X_test)
# Evaluate the model
print("\nModel Accuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:")
print(classification_report(y_test, y_pred))
print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))
# Trace the XGBoost training, prediction, and evaluation operation
with mlflow.start_span(name="xgboost_churn_prediction", span_type=SpanType.TASK) as span:
    span.set_inputs({
        "train_shape": list(X_train.shape),
        "test_shape": list(X_test.shape),
        "n_estimators": 100,
        "learning_rate": 0.1,
        "max_depth": 3,
    })
    xgb_model = XGBClassifier(
        n_estimators=100,
        learning_rate=0.1,
        max_depth=3,
        random_state=42,
        eval_metric="logloss"
    )
    xgb_model.fit(X_train, y_train)
    xgb_pred = xgb_model.predict(X_test)
    xgb_accuracy = accuracy_score(y_test, xgb_pred)
    span.set_outputs({"accuracy": xgb_accuracy})

# Evaluate XGBoost
print("\nXGBoost Accuracy:", xgb_accuracy)
print("\nXGBoost Classification Report:")
print(classification_report(y_test, xgb_pred))
print("\nXGBoost Confusion Matrix:")
print(confusion_matrix(y_test, xgb_pred))

trace_id = mlflow.get_last_active_trace_id()
print("XGBoost trace ID:", trace_id)

mlflow.flush_trace_async_logging()
if trace_id:
    persisted_trace = MlflowClient(tracking_uri="http://127.0.0.1:5000").get_trace(trace_id)
    persisted_experiment_id = persisted_trace.info.experiment_id
    print("Persisted experiment ID:", persisted_experiment_id)
    print("Persisted trace spans:")
    for trace_span in persisted_trace.data.spans:
        print(
            "-",
            trace_span.name,
            "type=" + str(trace_span.span_type),
            "span_id=" + trace_span.span_id,
        )
    if str(persisted_experiment_id) != "1":
        raise RuntimeError(
            f"Persisted trace experiment mismatch: expected 1, got {persisted_experiment_id}"
        )
    print("Confirmed: persisted trace belongs to experiment ID 1.")
else:
    raise RuntimeError("No active trace ID was captured.")

import joblib
# Save the trained XGBoost model
joblib.dump(xgb_model, "xgboost_model.pkl")
print("\nXGBoost model saved successfully!")
# MLflow Experiment Tracking
with mlflow.start_run(run_name="XGBoost_Model"):
    # Log model parameters
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("learning_rate", 0.1)
    mlflow.log_param("max_depth", 3)
    # Log evaluation metrics
    mlflow.log_metric("accuracy", xgb_accuracy)
    print("\nMLflow tracking completed!")