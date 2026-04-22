from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


WEATHER_OPTIONS = ["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"]
TRAFFIC_OPTIONS = ["Low", "Medium", "High"]
VEHICLE_OPTIONS = ["Bike", "Scooter", "Car"]
DAY_OPTIONS = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_delivery_data(
    n_rows: int = 1500, random_state: int = 42
) -> pd.DataFrame:
    """Generate a realistic synthetic dataset for delivery time prediction."""
    rng = np.random.default_rng(random_state)

    order_hour = rng.integers(8, 23, size=n_rows)
    day_of_week = rng.choice(
        DAY_OPTIONS,
        size=n_rows,
        p=[0.14, 0.14, 0.14, 0.14, 0.17, 0.14, 0.13],
    )
    weekend_flag = np.isin(day_of_week, ["Saturday", "Sunday"]).astype(int)
    is_peak_hour = np.isin(order_hour, [12, 13, 19, 20, 21]).astype(int)

    weather = rng.choice(
        WEATHER_OPTIONS,
        size=n_rows,
        p=[0.40, 0.20, 0.18, 0.08, 0.14],
    )

    traffic_probs = []
    for peak, weekend in zip(is_peak_hour, weekend_flag):
        if peak:
            traffic_probs.append([0.08, 0.34, 0.58])
        elif weekend:
            traffic_probs.append([0.30, 0.48, 0.22])
        else:
            traffic_probs.append([0.24, 0.50, 0.26])
    traffic_level = np.array(
        [rng.choice(TRAFFIC_OPTIONS, p=prob) for prob in traffic_probs]
    )

    vehicle_probs = []
    for traffic in traffic_level:
        if traffic == "High":
            vehicle_probs.append([0.48, 0.32, 0.20])
        elif traffic == "Medium":
            vehicle_probs.append([0.40, 0.32, 0.28])
        else:
            vehicle_probs.append([0.24, 0.26, 0.50])
    vehicle_type = np.array(
        [rng.choice(VEHICLE_OPTIONS, p=prob) for prob in vehicle_probs]
    )

    distance_base = rng.gamma(shape=2.5, scale=2.1, size=n_rows) + 0.6
    delivery_distance_km = np.clip(
        distance_base + 0.4 * is_peak_hour + 0.2 * weekend_flag, 0.8, 20.0
    )

    prep_base = rng.normal(16, 5.2, size=n_rows)
    preparation_time_min = np.clip(
        prep_base + 2.2 * is_peak_hour + 0.35 * delivery_distance_km, 6, 38
    )

    courier_experience_yrs = np.clip(rng.normal(4.8, 2.4, size=n_rows), 0.5, 15.0)

    weather_delay = pd.Series(weather).map(
        {"Sunny": 0.0, "Cloudy": 1.5, "Rainy": 6.5, "Stormy": 11.5, "Foggy": 5.0}
    ).to_numpy()
    traffic_delay = pd.Series(traffic_level).map(
        {"Low": 0.0, "Medium": 5.5, "High": 12.5}
    ).to_numpy()

    vehicle_effect = np.zeros(n_rows)
    bike_mask = vehicle_type == "Bike"
    scooter_mask = vehicle_type == "Scooter"
    car_mask = vehicle_type == "Car"

    vehicle_effect[bike_mask] += np.where(
        (traffic_level[bike_mask] == "High") & (delivery_distance_km[bike_mask] <= 6),
        -3.5,
        1.2,
    )
    vehicle_effect[scooter_mask] += np.where(
        delivery_distance_km[scooter_mask] <= 8,
        -1.3,
        0.9,
    )
    vehicle_effect[car_mask] += np.where(
        traffic_level[car_mask] == "Low",
        -1.8,
        3.0,
    )

    experience_effect = -2.2 * _sigmoid(courier_experience_yrs - 4.0)
    weekend_delay = 1.4 * weekend_flag
    peak_delay = 5.4 * is_peak_hour
    distance_effect = 3.5 * delivery_distance_km
    interaction = 0.22 * delivery_distance_km * (traffic_delay / 5.0)
    noise = rng.normal(0, 4.2, size=n_rows)

    delivery_time_min = (
        8
        + distance_effect
        + preparation_time_min
        + weather_delay
        + traffic_delay
        + vehicle_effect
        + peak_delay
        + weekend_delay
        + interaction
        + experience_effect
        + noise
    )
    delivery_time_min = np.clip(delivery_time_min, 15, 120).round(2)

    data = pd.DataFrame(
        {
            "delivery_distance_km": delivery_distance_km.round(2),
            "weather": weather,
            "traffic_level": traffic_level,
            "vehicle_type": vehicle_type,
            "preparation_time_min": preparation_time_min.round(2),
            "courier_experience_yrs": courier_experience_yrs.round(2),
            "order_hour": order_hour,
            "day_of_week": day_of_week,
            "is_peak_hour": is_peak_hour,
            "delivery_time_min": delivery_time_min,
        }
    )

    missing_rate = 0.015
    for column in [
        "weather",
        "traffic_level",
        "vehicle_type",
        "preparation_time_min",
        "courier_experience_yrs",
    ]:
        mask = rng.random(n_rows) < missing_rate
        data.loc[mask, column] = np.nan

    duplicate_rows = data.sample(25, random_state=random_state)
    data = pd.concat([data, duplicate_rows], ignore_index=True)
    return data


def save_synthetic_dataset(
    output_path: str | Path = "data/delivery_data.csv",
    n_rows: int = 1500,
    random_state: int = 42,
) -> Path:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    data = generate_synthetic_delivery_data(n_rows=n_rows, random_state=random_state)
    data.to_csv(output, index=False)
    return output


if __name__ == "__main__":
    saved_path = save_synthetic_dataset()
    print(f"Synthetic dataset saved to {saved_path.resolve()}")
