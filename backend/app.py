import json
import os
from datetime import datetime

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model", "price_model.joblib")
METRICS_PATH = os.path.join(BASE_DIR, "model", "metrics.json")

app = Flask(__name__)
CORS(app, resources={r"/*": {"origins": os.getenv("FRONTEND_ORIGIN", "*")}})

model_bundle = None
metrics = None


def load_assets() -> None:
    global model_bundle, metrics

    if os.path.exists(MODEL_PATH):
        model_bundle = joblib.load(MODEL_PATH)
    if os.path.exists(METRICS_PATH):
        with open(METRICS_PATH, "r", encoding="utf-8") as fp:
            metrics = json.load(fp)


load_assets()


@app.get("/")
def root():
    return jsonify(
        {
            "service": "Real Estate Price Prediction API",
            "status": "ok",
            "model_loaded": model_bundle is not None,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    )


@app.get("/health")
def health():
    return jsonify(
        {
            "status": "healthy",
            "model_loaded": model_bundle is not None,
            "timestamp": datetime.utcnow().isoformat() + "Z",
        }
    )


@app.get("/model-metrics")
def model_metrics():
    if metrics is None:
        return (
            jsonify(
                {
                    "error": "Metrics are unavailable. Train the model first with: python train_model.py"
                }
            ),
            404,
        )
    return jsonify(metrics)


def validate_payload(payload: dict) -> tuple[bool, str]:
    required_fields = {
        "city",
        "neighborhood",
        "property_type",
        "condition",
        "sqft",
        "bedrooms",
        "bathrooms",
        "lot_size",
        "year_built",
        "distance_city_center_km",
        "nearby_schools_rating",
    }

    missing = [field for field in required_fields if field not in payload]
    if missing:
        return False, f"Missing required fields: {', '.join(sorted(missing))}"

    return True, ""


@app.post("/predict")
def predict():
    if model_bundle is None:
        return (
            jsonify(
                {
                    "error": "Model not found. Train model first with: python train_model.py"
                }
            ),
            500,
        )

    payload = request.get_json(silent=True) or {}
    is_valid, error_message = validate_payload(payload)
    if not is_valid:
        return jsonify({"error": error_message}), 400

    current_year = datetime.utcnow().year
    input_row = {
        "city": str(payload["city"]),
        "neighborhood": str(payload["neighborhood"]),
        "property_type": str(payload["property_type"]),
        "condition": str(payload["condition"]),
        "sqft": float(payload["sqft"]),
        "bedrooms": int(payload["bedrooms"]),
        "bathrooms": float(payload["bathrooms"]),
        "lot_size": float(payload["lot_size"]),
        "distance_city_center_km": float(payload["distance_city_center_km"]),
        "nearby_schools_rating": float(payload["nearby_schools_rating"]),
        "property_age": max(0, current_year - int(payload["year_built"])),
    }

    input_df = pd.DataFrame([input_row])
    prediction = float(model_bundle["model"].predict(input_df)[0])

    return jsonify(
        {
            "predicted_price": round(prediction, 2),
            "currency": "USD",
            "input": payload,
        }
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.getenv("PORT", "5000")), debug=True)
