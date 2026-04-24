import json
import os
from datetime import datetime

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "housing_data.csv")
MODEL_DIR = os.path.join(BASE_DIR, "model")
MODEL_PATH = os.path.join(MODEL_DIR, "price_model.joblib")
METRICS_PATH = os.path.join(MODEL_DIR, "metrics.json")


def maybe_generate_sample_data(path: str, n: int = 800) -> None:
    if os.path.exists(path):
        return

    rng = np.random.default_rng(7)
    cities = ["Austin", "Seattle", "Boston", "Denver"]
    neighborhoods = ["Downtown", "Midtown", "Suburban", "Riverside"]
    property_types = ["Apartment", "Condo", "House", "Townhouse"]
    conditions = ["Poor", "Fair", "Good", "Excellent"]

    rows = []
    for _ in range(n):
        city = rng.choice(cities)
        neighborhood = rng.choice(neighborhoods)
        ptype = rng.choice(property_types)
        condition = rng.choice(conditions)

        sqft = rng.integers(450, 4500)
        bedrooms = rng.integers(1, 7)
        bathrooms = rng.choice([1.0, 1.5, 2.0, 2.5, 3.0, 4.0])
        lot_size = rng.integers(300, 9000)
        year_built = rng.integers(1970, 2025)
        distance_city_center_km = rng.uniform(0.5, 35)
        nearby_schools_rating = rng.uniform(2.5, 10)

        city_factor = {"Austin": 1.0, "Seattle": 1.35, "Boston": 1.3, "Denver": 1.12}[city]
        condition_factor = {
            "Poor": 0.85,
            "Fair": 0.95,
            "Good": 1.05,
            "Excellent": 1.18,
        }[condition]
        type_factor = {
            "Apartment": 0.95,
            "Condo": 1.02,
            "House": 1.13,
            "Townhouse": 1.07,
        }[ptype]
        neighborhood_factor = {
            "Downtown": 1.2,
            "Midtown": 1.1,
            "Suburban": 0.98,
            "Riverside": 1.05,
        }[neighborhood]

        age = datetime.utcnow().year - year_built
        base_price = (
            50000
            + sqft * 230
            + bedrooms * 18000
            + bathrooms * 14000
            + lot_size * 9
            - distance_city_center_km * 3200
            + nearby_schools_rating * 12500
            - age * 850
        )

        noise = rng.normal(0, 30000)
        price = max(45000, base_price * city_factor * condition_factor * type_factor * neighborhood_factor + noise)

        rows.append(
            {
                "city": city,
                "neighborhood": neighborhood,
                "property_type": ptype,
                "condition": condition,
                "sqft": int(sqft),
                "bedrooms": int(bedrooms),
                "bathrooms": float(bathrooms),
                "lot_size": int(lot_size),
                "year_built": int(year_built),
                "distance_city_center_km": round(float(distance_city_center_km), 3),
                "nearby_schools_rating": round(float(nearby_schools_rating), 2),
                "price": round(float(price), 2),
            }
        )

    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


def load_and_prepare_data(path: str) -> tuple[pd.DataFrame, pd.Series]:
    df = pd.read_csv(path)

    df = df.drop_duplicates()
    df = df[df["price"] > 0].copy()

    for col in ["city", "neighborhood", "property_type", "condition"]:
        df[col] = df[col].fillna("Unknown").astype(str)

    numeric_cols = [
        "sqft",
        "bedrooms",
        "bathrooms",
        "lot_size",
        "year_built",
        "distance_city_center_km",
        "nearby_schools_rating",
        "price",
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
        df[col] = df[col].fillna(df[col].median())

    current_year = datetime.utcnow().year
    df["property_age"] = (current_year - df["year_built"]).clip(lower=0)

    X = df[
        [
            "city",
            "neighborhood",
            "property_type",
            "condition",
            "sqft",
            "bedrooms",
            "bathrooms",
            "lot_size",
            "distance_city_center_km",
            "nearby_schools_rating",
            "property_age",
        ]
    ]
    y = df["price"]
    return X, y


def train() -> None:
    maybe_generate_sample_data(DATA_PATH)
    X, y = load_and_prepare_data(DATA_PATH)

    categorical_features = ["city", "neighborhood", "property_type", "condition"]
    numeric_features = [
        "sqft",
        "bedrooms",
        "bathrooms",
        "lot_size",
        "distance_city_center_km",
        "nearby_schools_rating",
        "property_age",
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
            ("num", StandardScaler(), numeric_features),
        ]
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", RandomForestRegressor(random_state=42)),
        ]
    )

    param_grid = {
        "model__n_estimators": [150, 250],
        "model__max_depth": [None, 18],
        "model__min_samples_split": [2, 5],
        "model__min_samples_leaf": [1, 2],
    }

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    grid = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        cv=5,
        scoring="neg_mean_absolute_error",
        n_jobs=-1,
        verbose=1,
    )
    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_
    predictions = best_model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    metrics = {
        "mae": round(float(mae), 4),
        "rmse": round(float(rmse), 4),
        "r2": round(float(r2), 4),
        "best_params": grid.best_params_,
        "training_rows": int(X_train.shape[0]),
        "testing_rows": int(X_test.shape[0]),
        "generated_at": datetime.utcnow().isoformat() + "Z",
    }

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump({"model": best_model, "features": list(X.columns)}, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as fp:
        json.dump(metrics, fp, indent=2)

    print("Training completed")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    train()
