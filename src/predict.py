from pathlib import Path

import joblib
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "churn_pipeline.joblib"


def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run training first."
        )

    return joblib.load(MODEL_PATH)


def predict_churn(
    customer_data: dict,
    model=None,
):

    if model is None:
        model = load_model()

    df = pd.DataFrame([customer_data])

    # Match the training feature schema
    expected_columns = list(
        model.feature_names_in_
    )

    missing = set(expected_columns) - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing customer features: {sorted(missing)}"
        )

    df = df[expected_columns]

    if "Total Charges" in df.columns:
        df["Total Charges"] = pd.to_numeric(
            df["Total Charges"],
            errors="coerce",
        )

    prediction = int(model.predict(df)[0])

    probability = float(
        model.predict_proba(df)[0, 1]
    )

    return {
        "prediction": prediction,
        "churn_probability": round(probability, 4),
    }