from __future__ import annotations

import pandas as pd


DAY_TO_INDEX = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

WEATHER_RISK = {"Sunny": 1, "Cloudy": 2, "Foggy": 3, "Rainy": 4, "Stormy": 5}
TRAFFIC_RISK = {"Low": 1, "Medium": 2, "High": 3}
VEHICLE_SPEED_SCORE = {"Bike": 3, "Scooter": 2, "Car": 1}


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create explainable features used across training and inference."""
    engineered = df.copy()

    engineered["day_index"] = engineered["day_of_week"].map(DAY_TO_INDEX)
    engineered["weekend_flag"] = engineered["day_of_week"].isin(
        ["Saturday", "Sunday"]
    ).astype(int)

    computed_peak = engineered["order_hour"].between(12, 14) | engineered[
        "order_hour"
    ].between(19, 21)
    if "is_peak_hour" in engineered.columns:
        engineered["peak_hour_flag"] = engineered["is_peak_hour"].fillna(
            computed_peak.astype(int)
        )
    else:
        engineered["peak_hour_flag"] = computed_peak.astype(int)
        engineered["is_peak_hour"] = engineered["peak_hour_flag"]

    engineered["weather_risk"] = engineered["weather"].map(WEATHER_RISK)
    engineered["traffic_risk"] = engineered["traffic_level"].map(TRAFFIC_RISK)
    engineered["vehicle_speed_score"] = engineered["vehicle_type"].map(
        VEHICLE_SPEED_SCORE
    )

    engineered["traffic_weather_risk_score"] = (
        engineered["weather_risk"] * engineered["traffic_risk"]
    )
    engineered["distance_prep_interaction"] = (
        engineered["delivery_distance_km"] * engineered["preparation_time_min"]
    )
    engineered["distance_peak_interaction"] = (
        engineered["delivery_distance_km"] * engineered["peak_hour_flag"]
    )
    engineered["experience_distance_ratio"] = engineered[
        "courier_experience_yrs"
    ] / engineered["delivery_distance_km"].clip(lower=1.0)

    return engineered
