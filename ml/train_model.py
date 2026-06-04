"""Train and evaluate a credit score classification model."""

import os
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

INPUT_PATH = "data/cleaned_data.csv"
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "model_pipeline.pkl")
LABEL_ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
FEATURE_NAMES_PATH = os.path.join(MODELS_DIR, "feature_names.pkl")
TARGET_COLUMN = "Credit_Score"

FEATURES = [
    "Age",
    "Annual_Income",
    "Outstanding_Debt",
    "Credit_Utilization_Ratio",
    "Num_of_Delayed_Payment",
    "Credit_History_Age",
    "Monthly_Balance",
    "Num_Credit_Card",
    "Interest_Rate",
    "Delay_from_due_date",
]


def load_and_prepare(filepath: str) -> tuple[pd.DataFrame, np.ndarray, LabelEncoder]:
    """Load data, separate X and y, encode labels."""
    df = pd.read_csv(filepath)
    X = df[FEATURES]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[TARGET_COLUMN])
    return X, y, label_encoder


def build_pipeline() -> Pipeline:
    """Return sklearn Pipeline: StandardScaler + RandomForestClassifier(
    n_estimators=200, random_state=42, n_jobs=-1)."""
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=200,
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def evaluate(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
) -> dict[str, Any]:
    """Print accuracy + classification report, return metrics dict."""
    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    target_names = label_encoder.classes_.tolist()

    print(f"\nAccuracy: {accuracy * 100:.1f}%")
    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=target_names,
        )
    )

    return {
        "accuracy": accuracy,
        "classification_report": classification_report(
            y_test,
            y_pred,
            target_names=target_names,
            output_dict=True,
        ),
    }


def save_artifacts(
    model: Pipeline,
    label_encoder: LabelEncoder,
    feature_names: list[str],
) -> None:
    """Save all three pkl files using joblib."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    joblib.dump(label_encoder, LABEL_ENCODER_PATH)
    joblib.dump(feature_names, FEATURE_NAMES_PATH)
    print(f"\nSaved model pipeline to: {MODEL_PATH}")
    print(f"Saved label encoder to: {LABEL_ENCODER_PATH}")
    print(f"Saved feature names to: {FEATURE_NAMES_PATH}")


def main() -> None:
    """Full training run with progress prints."""
    print("Starting credit score model training...\n")

    print(f"[1/5] Loading and preparing data from {INPUT_PATH}")
    X, y, label_encoder = load_and_prepare(INPUT_PATH)
    print(f"Samples: {len(X)}, Features: {len(FEATURES)}")
    print(f"Classes: {list(label_encoder.classes_)}")

    print("\n[2/5] Splitting data (stratified 80/20)")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )
    print(f"Train size: {len(X_train)}, Test size: {len(X_test)}")

    print("\n[3/5] Building and fitting pipeline")
    model = build_pipeline()
    model.fit(X_train, y_train)
    print("Model training complete.")

    print("\n[4/5] Evaluating on test set")
    metrics = evaluate(model, X_test, y_test, label_encoder)

    print("\n[5/5] Saving artifacts")
    save_artifacts(model, label_encoder, FEATURES)

    accuracy_pct = metrics["accuracy"] * 100
    print(f"\nTraining complete. Accuracy: {accuracy_pct:.1f}%")


if __name__ == "__main__":
    main()
