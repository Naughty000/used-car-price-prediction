"""Turns the details of one car into the exact columns the saved model expects."""
import pandas as pd

OWNER_ORDER = {"Test Drive Car": 0, "First Owner": 1, "Second Owner": 2, "Third Owner": 3, "Fourth & Above Owner": 4}


def prepare_inputs(car, reference_year, input_columns):
    """car: a dict with brand, year, km_driven, fuel, seller_type, transmission, owner, mileage,
    engine, max_power, torque_nm and seats. Returns a one-row DataFrame for model.predict()."""
    age = max(reference_year - int(car["year"]), 1)
    row = {
        "km_driven": car["km_driven"], "fuel": car["fuel"], "seller_type": car["seller_type"],
        "transmission": car["transmission"], "mileage": car["mileage"], "engine": car["engine"],
        "max_power": car["max_power"], "seats": car["seats"], "torque_nm": car["torque_nm"],
        "mileage_is_km_per_kg": car.get("mileage_is_km_per_kg", int(car["fuel"] in ("CNG", "LPG"))),
        "brand": car["brand"], "car_age": age, "km_per_year": car["km_driven"] / age,
        "bhp_per_litre": car["max_power"] / (car["engine"] / 1000),
        "owner_rank": OWNER_ORDER.get(car["owner"], 1),
    }
    return pd.DataFrame([row])[input_columns]
