"""FastAPI backend for credit score prediction, SHAP explanations, and simulation."""

from contextlib import asynccontextmanager
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

MODEL_PATH = "models/model_pipeline.pkl"
LABEL_ENCODER_PATH = "models/label_encoder.pkl"
FEATURE_NAMES_PATH = "models/feature_names.pkl"

BAND_RANK = {"Poor": 0, "Standard": 1, "Good": 2}


class CreditInput(BaseModel):
    """Validated input features for credit score prediction."""

    age: int = Field(..., ge=18, le=100)
    annual_income: float = Field(..., gt=0)
    outstanding_debt: float = Field(..., ge=0)
    credit_utilization_ratio: float = Field(..., ge=0, le=100)
    num_of_delayed_payment: int = Field(..., ge=0)
    credit_history_age: float = Field(..., ge=0)
    monthly_balance: float
    num_credit_card: int = Field(..., ge=0)
    interest_rate: float = Field(..., ge=0)
    delay_from_due_date: float = Field(..., ge=0)


class SimulateInput(CreditInput):
    """Credit input with optional fields for what-if simulation."""

    new_outstanding_debt: float | None = None
    new_credit_utilization: float | None = None


def input_to_df(data: CreditInput, feature_names: list[str]) -> pd.DataFrame:
    """Map CreditInput fields to the exact feature column names the model expects."""
    row = {
        "Age": data.age,
        "Annual_Income": data.annual_income,
        "Outstanding_Debt": data.outstanding_debt,
        "Credit_Utilization_Ratio": data.credit_utilization_ratio,
        "Num_of_Delayed_Payment": data.num_of_delayed_payment,
        "Credit_History_Age": data.credit_history_age,
        "Monthly_Balance": data.monthly_balance,
        "Num_Credit_Card": data.num_credit_card,
        "Interest_Rate": data.interest_rate,
        "Delay_from_due_date": data.delay_from_due_date,
    }
    return pd.DataFrame([row], columns=feature_names)


def _get_classifier(pipeline: Pipeline) -> Any:
    """Return the RandomForest step from the saved sklearn pipeline."""
    if "classifier" in pipeline.named_steps:
        return pipeline.named_steps["classifier"]
    if "randomforestclassifier" in pipeline.named_steps:
        return pipeline.named_steps["randomforestclassifier"]
    raise KeyError("RandomForest classifier step not found in pipeline.")


def _extract_class_shap_values(
    shap_values: Any,
    sample_index: int,
    class_index: int,
    n_features: int,
) -> np.ndarray:
    """Extract SHAP values for one sample and one predicted class."""
    if isinstance(shap_values, list):
        return np.asarray(shap_values[class_index][sample_index]).flatten()

    shap_array = np.asarray(shap_values)

    if shap_array.ndim == 3:
        # SHAP >= 0.45 often returns (samples, features, classes)
        if shap_array.shape[1] == n_features:
            return shap_array[sample_index, :, class_index]
        # Alternate layout: (samples, classes, features)
        if shap_array.shape[2] == n_features:
            return shap_array[sample_index, class_index, :]

    if shap_array.ndim == 2:
        return shap_array[sample_index]

    raise ValueError(f"Unexpected SHAP values shape: {shap_array.shape}")


def _run_prediction(
    pipeline: Pipeline,
    label_encoder: LabelEncoder,
    features_df: pd.DataFrame,
) -> dict[str, Any]:
    """Run the model and return score band, probabilities, and confidence."""
    probabilities_array = pipeline.predict_proba(features_df)[0]
    class_labels = label_encoder.classes_

    probabilities = {
        str(class_labels[index]): round(float(probabilities_array[index]), 4)
        for index in range(len(class_labels))
    }
    predicted_index = int(np.argmax(probabilities_array))
    score_band = str(class_labels[predicted_index])
    confidence = round(float(probabilities_array[predicted_index]), 4)

    return {
        "score_band": score_band,
        "probabilities": probabilities,
        "confidence": confidence,
    }


def _format_feature_name(feature_name: str) -> str:
    """Convert a model feature name into readable text."""
    return feature_name.replace("_", " ").lower()


def _build_plain_english(shap_values: list[dict[str, Any]]) -> str:
    """Create a short plain-English summary from SHAP impacts."""
    negative_features = [item for item in shap_values if item["direction"] == "hurts"]
    positive_features = [item for item in shap_values if item["direction"] == "helps"]

    if negative_features:
        top_negative = negative_features[0]
        return (
            f"Your {_format_feature_name(top_negative['feature'])} is your "
            "biggest negative factor."
        )

    if positive_features:
        top_positive = positive_features[0]
        return (
            f"Your {_format_feature_name(top_positive['feature'])} is your "
            "biggest positive factor."
        )

    return "No strong feature impacts were detected for this prediction."


def _build_simulation_message(
    original_band: str,
    simulated_band: str,
    improved: bool,
    data: SimulateInput,
) -> str:
    """Create a user-friendly simulation outcome message."""
    if improved:
        if data.new_outstanding_debt is not None:
            return f"Reducing your debt could move you to {simulated_band}"
        if data.new_credit_utilization is not None:
            return (
                f"Lowering your credit utilization could move you to {simulated_band}"
            )
        return f"These changes could move you to {simulated_band}"

    if original_band == simulated_band:
        return f"Your score band remains {simulated_band}"

    return f"These changes may move you from {original_band} to {simulated_band}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model artifacts once when the API starts."""
    try:
        app.state.model_pipeline = joblib.load(MODEL_PATH)
        app.state.label_encoder = joblib.load(LABEL_ENCODER_PATH)
        app.state.feature_names = joblib.load(FEATURE_NAMES_PATH)
        app.state.model_loaded = True
        print("Model loaded successfully")
    except Exception as exc:
        app.state.model_pipeline = None
        app.state.label_encoder = None
        app.state.feature_names = None
        app.state.model_loaded = False
        print(f"Model loading failed: {exc}")

    yield


app = FastAPI(
    title="Credit Score Explainer API",
    description="Predict credit score bands and explain model decisions.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health(request: Request) -> dict[str, Any]:
    """Return API health and whether the model artifacts are loaded."""
    return {
        "status": "ok",
        "model_loaded": bool(request.app.state.model_loaded),
    }


@app.post("/predict")
def predict(data: CreditInput, request: Request) -> dict[str, Any]:
    """Predict the credit score band and class probabilities."""
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        features_df = input_to_df(data, request.app.state.feature_names)
        return _run_prediction(
            request.app.state.model_pipeline,
            request.app.state.label_encoder,
            features_df,
        )
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Prediction failed. Please check your input and try again.",
        )


@app.post("/explain")
def explain(data: CreditInput, request: Request) -> dict[str, Any]:
    """Return SHAP-based feature impacts for the predicted class."""
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        pipeline: Pipeline = request.app.state.model_pipeline
        label_encoder: LabelEncoder = request.app.state.label_encoder
        feature_names: list[str] = request.app.state.feature_names

        features_df = input_to_df(data, feature_names)
        prediction = _run_prediction(pipeline, label_encoder, features_df)
        predicted_band = prediction["score_band"]

        scaler = pipeline.named_steps["scaler"]
        classifier = _get_classifier(pipeline)
        scaled_features = scaler.transform(features_df)

        # Use the classifier's internal class index (matches SHAP output order)
        predicted_class_index = int(classifier.predict(scaled_features)[0])

        explainer = shap.TreeExplainer(classifier)
        shap_values = explainer.shap_values(scaled_features)
        class_shap_values = _extract_class_shap_values(
            shap_values=shap_values,
            sample_index=0,
            class_index=predicted_class_index,
            n_features=len(feature_names),
        )

        shap_items: list[dict[str, Any]] = []
        for feature_name, impact_value in zip(feature_names, class_shap_values):
            impact = round(float(impact_value), 4)
            direction = "helps" if impact >= 0 else "hurts"
            shap_items.append(
                {
                    "feature": feature_name,
                    "impact": impact,
                    "direction": direction,
                }
            )

        shap_items.sort(key=lambda item: abs(item["impact"]), reverse=True)
        plain_english = _build_plain_english(shap_items)

        return {
            "shap_values": shap_items,
            "plain_english": plain_english,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Explanation failed. Please check your input and try again.",
        )


@app.post("/simulate")
def simulate(data: SimulateInput, request: Request) -> dict[str, Any]:
    """Apply optional changes and compare the original and simulated score bands."""
    if not request.app.state.model_loaded:
        raise HTTPException(status_code=500, detail="Model is not loaded.")

    try:
        pipeline: Pipeline = request.app.state.model_pipeline
        label_encoder: LabelEncoder = request.app.state.label_encoder
        feature_names: list[str] = request.app.state.feature_names

        original_features = input_to_df(data, feature_names)
        original_prediction = _run_prediction(
            pipeline, label_encoder, original_features
        )
        original_band = original_prediction["score_band"]

        simulated_data = data.model_copy()
        if data.new_outstanding_debt is not None:
            simulated_data.outstanding_debt = data.new_outstanding_debt
        if data.new_credit_utilization is not None:
            simulated_data.credit_utilization_ratio = data.new_credit_utilization

        simulated_features = input_to_df(simulated_data, feature_names)
        simulated_prediction = _run_prediction(
            pipeline, label_encoder, simulated_features
        )
        simulated_band = simulated_prediction["score_band"]

        improved = BAND_RANK[simulated_band] > BAND_RANK[original_band]
        message = _build_simulation_message(
            original_band, simulated_band, improved, data
        )

        return {
            "original_band": original_band,
            "simulated_band": simulated_band,
            "improved": improved,
            "message": message,
        }
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(
            status_code=500,
            detail="Simulation failed. Please check your input and try again.",
        )
