from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.feature_engineering import engineer_features


ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"


def load_best_artifacts(models_dir: str | Path | None = None) -> tuple[dict, object]:
    base_dir = Path(models_dir) if models_dir else MODELS_DIR
    metadata_path = base_dir / "best_model_metadata.json"
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Best model metadata not found at {metadata_path}. Train the project first."
        )

    with metadata_path.open("r", encoding="utf-8") as file:
        metadata = json.load(file)

    if metadata["model_type"] == "keras":
        from tensorflow import keras

        model = keras.models.load_model(base_dir / metadata["model_filename"])
    else:
        model = joblib.load(base_dir / metadata["model_filename"])
    return metadata, model


def _prepare_input_dataframe(
    delivery_distance_km: float,
    weather: str,
    traffic_level: str,
    vehicle_type: str,
    preparation_time_min: float,
    courier_experience_yrs: float,
    order_hour: int,
    day_of_week: str,
    peak_hour_flag: int,
) -> pd.DataFrame:
    data = pd.DataFrame(
        [
            {
                "delivery_distance_km": delivery_distance_km,
                "weather": weather,
                "traffic_level": traffic_level,
                "vehicle_type": vehicle_type,
                "preparation_time_min": preparation_time_min,
                "courier_experience_yrs": courier_experience_yrs,
                "order_hour": order_hour,
                "day_of_week": day_of_week,
                "is_peak_hour": peak_hour_flag,
            }
        ]
    )
    return engineer_features(data)


def predict_delivery_time(
    delivery_distance_km: float,
    weather: str,
    traffic_level: str,
    vehicle_type: str,
    preparation_time_min: float,
    courier_experience_yrs: float,
    order_hour: int,
    day_of_week: str,
    peak_hour_flag: int,
    models_dir: str | Path | None = None,
) -> dict[str, float | str]:
    metadata, model = load_best_artifacts(models_dir=models_dir)
    input_df = _prepare_input_dataframe(
        delivery_distance_km=delivery_distance_km,
        weather=weather,
        traffic_level=traffic_level,
        vehicle_type=vehicle_type,
        preparation_time_min=preparation_time_min,
        courier_experience_yrs=courier_experience_yrs,
        order_hour=order_hour,
        day_of_week=day_of_week,
        peak_hour_flag=peak_hour_flag,
    )

    if metadata["model_type"] == "keras":
        preprocessor = joblib.load(Path(models_dir or MODELS_DIR) / metadata["preprocessor_filename"])
        transformed = preprocessor.transform(input_df)
        prediction = model.predict(transformed, verbose=0).flatten()[0]
    else:
        prediction = model.predict(input_df)[0]

    prediction = float(np.round(prediction, 2))
    interpretation = (
        "Higher distance, traffic, preparation time, and bad weather typically increase the predicted time."
    )
    return {
        "predicted_delivery_time_min": prediction,
        "model_used": metadata["model_name"],
        "interpretation": interpretation,
    }


if __name__ == "__main__":
    result = predict_delivery_time(
        delivery_distance_km=6.5,
        weather="Rainy",
        traffic_level="High",
        vehicle_type="Bike",
        preparation_time_min=18,
        courier_experience_yrs=4,
        order_hour=20,
        day_of_week="Friday",
        peak_hour_flag=1,
    )
    print(result)
