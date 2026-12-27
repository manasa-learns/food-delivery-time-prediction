"""Data cleaning, training and prediction. Run `python model.py` to train."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "delivery.joblib"
MAX_KM = 25

NUMERIC = {  # name: (label, min, max, step, default)
    "age": ("Rider age", 18, 60, 1, 30),
    "rating": ("Rider rating", 1, 5, 0.1, 4.7),
    "hour": ("Hour of order (0-23)", 0, 23, 1, 19),
    "restaurant_lat": ("Restaurant latitude", 6, 37, "any", 12.9716),
    "restaurant_lon": ("Restaurant longitude", 68, 98, "any", 77.5946),
    "customer_lat": ("Customer latitude", 6, 37, "any", 13.0100),
    "customer_lon": ("Customer longitude", 68, 98, "any", 77.6300),
}
CATEGORICAL = {  # name: (label, choices, default)
    "weather": ("Weather", ["Sunny", "Cloudy", "Fog", "Windy", "Stormy", "Sandstorms"], "Sunny"),
    "traffic": ("Traffic", ["Low", "Medium", "High", "Jam"], "Medium"),
    "vehicle": ("Vehicle", ["motorcycle", "scooter", "electric_scooter"], "motorcycle"),
    "vehicle_condition": ("Vehicle condition (0 worst, 2 best)", ["0", "1", "2"], "1"),
    "order_type": ("Order type", ["Meal", "Snack", "Drinks", "Buffet"], "Meal"),
    "multiple_deliveries": ("Other orders carried", ["0", "1", "2", "3"], "0"),
    "festival": ("Festival day", ["No", "Yes"], "No"),
    "city": ("Area type", ["Urban", "Metropolitian", "Semi-Urban"], "Metropolitian"),
}
FEATURES = ["age", "rating", "hour", "distance_km", *CATEGORICAL]


def distance_km(lat1, lon1, lat2, lon2):
    """Straight-line (haversine) distance."""
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 12742 * np.arcsin(np.sqrt(a))


def load_data(path=ROOT / "data" / "orders.csv"):
    raw = pd.read_csv(path, dtype={"multiple_deliveries": str, "Vehicle_condition": str})
    # Some coordinates have a flipped sign. India is north and east, so take abs().
    coords = raw[["Restaurant_latitude", "Restaurant_longitude",
                  "Delivery_location_latitude", "Delivery_location_longitude"]].abs()
    X = pd.DataFrame({
        "age": raw.Delivery_person_Age,
        "rating": raw.Delivery_person_Ratings,
        "hour": raw.Time_Orderd.str.split(":").str[0].astype(int),
        "distance_km": distance_km(*(coords[c] for c in coords)),
        "weather": raw.Weatherconditions,
        "traffic": raw.Road_traffic_density,
        "vehicle": raw.Type_of_vehicle,
        "vehicle_condition": raw.Vehicle_condition,
        "order_type": raw.Type_of_order,
        "multiple_deliveries": raw.multiple_deliveries,
        "festival": raw.Festival,
        "city": raw.City,
    })
    # Rows with a restaurant at (0, 0) have no usable location.
    valid = (coords.Restaurant_latitude > 1) & (coords.Restaurant_longitude > 1) \
        & (X.distance_km <= MAX_KM)
    return X.loc[valid, FEATURES], raw.loc[valid, "Time_taken(min)"]


def make_pipeline(**options):
    encode = ColumnTransformer(
        [("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
          list(CATEGORICAL))], remainder="passthrough")
    model = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.06,
                                          random_state=42, **options)
    return Pipeline([("encode", encode), ("model", model)])


def train(path=MODEL_PATH):
    X, y = load_data()
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    models = {
        "estimate": make_pipeline().fit(X_train, y_train),
        "low": make_pipeline(loss="quantile", quantile=0.1).fit(X_train, y_train),
        "high": make_pipeline(loss="quantile", quantile=0.9).fit(X_train, y_train),
    }
    pred = models["estimate"].predict(X_test)
    low, high = models["low"].predict(X_test), models["high"].predict(X_test)
    no_distance = make_pipeline().fit(X_train.assign(distance_km=0.0), y_train)
    metrics = {
        "rows_used": len(X),
        "test_rows": len(X_test),
        "average_guess_mae": mean_absolute_error(y_test, np.full(len(y_test), y_train.mean())),
        "without_distance_mae": mean_absolute_error(
            y_test, no_distance.predict(X_test.assign(distance_km=0.0))),
        "model_mae": mean_absolute_error(y_test, pred),
        "model_r2": r2_score(y_test, pred),
        "range_coverage": float(((y_test >= low) & (y_test <= high)).mean()),
    }
    metrics = {k: round(float(v), 3) if isinstance(v, float) else v for k, v in metrics.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"models": models, "metrics": metrics}, path)
    return metrics


def validate(data):
    """Return (clean_record, errors)."""
    if not isinstance(data, dict):
        return None, {"body": "Send a JSON object."}
    record, errors = {}, {}
    for name, (_, low, high, _, _) in NUMERIC.items():
        try:
            value = float(data.get(name))
            if not low <= value <= high:
                raise ValueError
            record[name] = value
        except (TypeError, ValueError, OverflowError):
            errors[name] = f"Enter a number from {low} to {high}."
    for name, (_, choices, _) in CATEGORICAL.items():
        value = data.get(name)
        if isinstance(value, str) and value in choices:
            record[name] = value
        else:
            errors[name] = "Choose one of: " + ", ".join(choices) + "."
    if not errors:
        km = float(distance_km(record["restaurant_lat"], record["restaurant_lon"],
                               record["customer_lat"], record["customer_lon"]))
        if km <= MAX_KM:
            record["distance_km"] = km
        else:
            errors["customer_lat"] = f"Customer is {km:.0f} km away; the limit is {MAX_KM} km."
    return (None if errors else record), errors


def predict(bundle, record):
    frame = pd.DataFrame([record])[FEATURES]
    value = {name: float(m.predict(frame)[0]) for name, m in bundle["models"].items()}
    effects = []
    # What-if: how the estimate differs from calm conditions.
    for name, calm, label in [("traffic", "Low", "traffic"), ("weather", "Sunny", "weather"),
                              ("festival", "No", "the festival"),
                              ("multiple_deliveries", "0", "other orders")]:
        if record[name] != calm:
            other = float(bundle["models"]["estimate"].predict(frame.assign(**{name: calm}))[0])
            effects.append({"factor": label, "minutes": round(value["estimate"] - other, 1)})
    return {
        "minutes": round(value["estimate"]),
        "low": round(min(value["low"], value["estimate"])),
        "high": round(max(value["high"], value["estimate"])),
        "distance_km": round(record["distance_km"], 1),
        "effects": effects,
    }


if __name__ == "__main__":
    print(json.dumps(train(), indent=2))
