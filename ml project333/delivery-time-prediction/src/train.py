from __future__ import annotations

import json
import io
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

try:
    from tensorflow import keras
    from tensorflow.keras import callbacks, layers

    TENSORFLOW_AVAILABLE = True
except ModuleNotFoundError:
    keras = None
    callbacks = None
    layers = None
    TENSORFLOW_AVAILABLE = False

from src.evaluate import (
    calculate_metrics,
    create_comparison_table,
    save_actual_vs_predicted_plot,
    save_ann_loss_plot,
    save_decision_tree_feature_importance,
    save_model_comparison_plot,
)
from src.preprocess import (
    build_preprocessor,
    get_feature_lists,
    load_dataset,
    prepare_features,
    split_data,
)


ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT_DIR / "data" / "delivery_data.csv"
REPORTS_DIR = ROOT_DIR / "reports"
MODELS_DIR = ROOT_DIR / "models"


def create_eda_report(df: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    plt.figure(figsize=(8, 5))
    sns.histplot(df["delivery_time_min"], bins=30, kde=True, color="#457b9d")
    plt.title("Distribution of Delivery Time")
    plt.tight_layout()
    plt.savefig(output_dir / "hist_delivery_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=df,
        x="delivery_distance_km",
        y="delivery_time_min",
        hue="traffic_level",
        alpha=0.75,
    )
    plt.title("Distance vs Delivery Time")
    plt.tight_layout()
    plt.savefig(output_dir / "scatter_distance_vs_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="traffic_level",
        y="delivery_time_min",
        hue="traffic_level",
        palette="Set2",
        legend=False,
    )
    plt.title("Traffic Level vs Delivery Time")
    plt.tight_layout()
    plt.savefig(output_dir / "box_traffic_vs_time.png", dpi=200)
    plt.close()

    plt.figure(figsize=(8, 5))
    sns.boxplot(
        data=df,
        x="weather",
        y="delivery_time_min",
        hue="weather",
        palette="Set3",
        legend=False,
    )
    plt.title("Weather vs Delivery Time")
    plt.tight_layout()
    plt.savefig(output_dir / "box_weather_vs_time.png", dpi=200)
    plt.close()

    corr_df = df.copy()
    for column in corr_df.select_dtypes(include=["object", "string"]).columns:
        corr_df[column] = pd.factorize(corr_df[column])[0]

    plt.figure(figsize=(12, 8))
    sns.heatmap(corr_df.corr(numeric_only=True), annot=True, cmap="coolwarm", fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=200)
    plt.close()

    observations = """
1. Delivery time generally increases as delivery distance increases.
2. High traffic and stormy or rainy weather create noticeably longer delivery times.
3. Peak-hour orders show higher delays because traffic and preparation time are both elevated.
4. Courier experience helps reduce time slightly, especially for medium-distance orders.
5. Preparation time is strongly related to final delivery duration because it contributes directly to total order completion time.
""".strip()
    (output_dir / "eda_observations.txt").write_text(observations, encoding="utf-8")


def build_sklearn_models(preprocessor):
    return {
        "Linear Regression": Pipeline(
            steps=[("preprocessor", preprocessor), ("model", LinearRegression())]
        ),
        "KNN Regressor": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", KNeighborsRegressor(n_neighbors=7, weights="distance")),
            ]
        ),
        "Decision Tree Regressor": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", DecisionTreeRegressor(max_depth=8, min_samples_leaf=5, random_state=42)),
            ]
        ),
        "Support Vector Regressor": Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", SVR(kernel="rbf", C=40, gamma="scale", epsilon=0.2)),
            ]
        ),
    }


def build_ann_model(input_dim: int) -> keras.Model:
    if not TENSORFLOW_AVAILABLE:
        raise ImportError("TensorFlow is not installed in the current Python environment.")
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,)),
            layers.Dense(64, activation="relu"),
            layers.Dropout(0.15),
            layers.Dense(32, activation="relu"),
            layers.Dense(16, activation="relu"),
            layers.Dense(1),
        ]
    )
    model.compile(optimizer="adam", loss="mse", metrics=["mae"])
    return model


def save_dataset_report(df: pd.DataFrame, output_dir: Path) -> None:
    sample_records = df.head(10).to_string(index=False)
    info_buffer = io.StringIO()
    df.info(buf=info_buffer)
    info_text = info_buffer.getvalue()
    summary_stats = df.describe(include="all").transpose().to_string()

    report_text = f"""Dataset Sample Records
======================
{sample_records}

Dataset Info
============
{info_text}

Summary Statistics
==================
{summary_stats}
"""
    (output_dir / "dataset_report.txt").write_text(report_text, encoding="utf-8")


def train_all_models() -> dict:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    df = load_dataset(DATA_PATH)
    save_dataset_report(df, REPORTS_DIR)
    create_eda_report(df, REPORTS_DIR)

    X, y = prepare_features(df)
    X_train, X_test, y_train, y_test = split_data(X, y)
    preprocessor = build_preprocessor(X_train)
    sklearn_models = build_sklearn_models(preprocessor)

    results: dict[str, dict[str, float]] = {}
    predictions: dict[str, pd.Series] = {}
    fitted_models: dict[str, object] = {}

    for model_name, pipeline in sklearn_models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        results[model_name] = calculate_metrics(y_test, y_pred)
        predictions[model_name] = y_pred
        fitted_models[model_name] = pipeline

    ann_status = "trained"
    if TENSORFLOW_AVAILABLE:
        ann_preprocessor = build_preprocessor(X_train)
        X_train_ann = ann_preprocessor.fit_transform(X_train)
        X_test_ann = ann_preprocessor.transform(X_test)
        ann_model = build_ann_model(X_train_ann.shape[1])
        early_stopping = callbacks.EarlyStopping(
            monitor="val_loss", patience=10, restore_best_weights=True
        )
        history = ann_model.fit(
            X_train_ann,
            y_train,
            validation_split=0.15,
            epochs=120,
            batch_size=32,
            verbose=0,
            callbacks=[early_stopping],
        )
        ann_pred = ann_model.predict(X_test_ann, verbose=0).flatten()
        results["Artificial Neural Network"] = calculate_metrics(y_test, ann_pred)
        predictions["Artificial Neural Network"] = ann_pred
        fitted_models["Artificial Neural Network"] = ann_model
        save_ann_loss_plot(history, REPORTS_DIR)
    else:
        ann_status = (
            "skipped: TensorFlow is unavailable in this environment. "
            "Use Python 3.11 or 3.12 to train the ANN model."
        )
        (REPORTS_DIR / "ann_training_status.txt").write_text(ann_status, encoding="utf-8")

    comparison_df = create_comparison_table(results)
    comparison_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)
    save_model_comparison_plot(comparison_df, REPORTS_DIR)

    best_row = comparison_df.iloc[0]
    best_model_name = str(best_row["Model"])
    best_predictions = predictions[best_model_name]
    save_actual_vs_predicted_plot(y_test, best_predictions, best_model_name, REPORTS_DIR)

    dt_pipeline = fitted_models["Decision Tree Regressor"]
    dt_preprocessor = dt_pipeline.named_steps["preprocessor"]
    dt_model = dt_pipeline.named_steps["model"]
    feature_names = dt_preprocessor.get_feature_names_out()
    save_decision_tree_feature_importance(
        feature_names, dt_model.feature_importances_, REPORTS_DIR
    )

    metadata = {
        "model_name": best_model_name,
        "target_column": "delivery_time_min",
    }

    if best_model_name == "Artificial Neural Network":
        model_filename = "best_ann_model.keras"
        preprocessor_filename = "best_ann_preprocessor.joblib"
        ann_model.save(MODELS_DIR / model_filename)
        joblib.dump(ann_preprocessor, MODELS_DIR / preprocessor_filename)
        metadata["model_type"] = "keras"
        metadata["model_filename"] = model_filename
        metadata["preprocessor_filename"] = preprocessor_filename
    else:
        model_filename = "best_model.joblib"
        joblib.dump(fitted_models[best_model_name], MODELS_DIR / model_filename)
        metadata["model_type"] = "sklearn"
        metadata["model_filename"] = model_filename

    with (MODELS_DIR / "best_model_metadata.json").open("w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=2)

    training_summary = {
        "best_model_name": best_model_name,
        "metrics": results,
        "ann_status": ann_status,
        "comparison_table_path": str(REPORTS_DIR / "model_comparison.csv"),
    }
    with (REPORTS_DIR / "training_summary.json").open("w", encoding="utf-8") as file:
        json.dump(training_summary, file, indent=2)

    return training_summary


if __name__ == "__main__":
    summary = train_all_models()
    print(json.dumps(summary, indent=2))
