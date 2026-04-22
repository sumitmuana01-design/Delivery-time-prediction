from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calculate_metrics(y_true, y_pred) -> dict[str, float]:
    mse = mean_squared_error(y_true, y_pred)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
        "R2": r2_score(y_true, y_pred),
    }


def create_comparison_table(results: dict[str, dict[str, float]]) -> pd.DataFrame:
    comparison_df = pd.DataFrame(results).T.reset_index()
    comparison_df = comparison_df.rename(columns={"index": "Model"})
    comparison_df = comparison_df.sort_values(by=["RMSE", "MAE"], ascending=True)
    return comparison_df


def save_model_comparison_plot(comparison_df: pd.DataFrame, output_dir: str | Path) -> Path:
    output_path = Path(output_dir) / "model_comparison_rmse.png"
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=comparison_df,
        x="RMSE",
        y="Model",
        hue="Model",
        palette="viridis",
        legend=False,
    )
    plt.title("Model Comparison Based on RMSE")
    plt.xlabel("RMSE")
    plt.ylabel("Model")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_actual_vs_predicted_plot(
    y_true, y_pred, model_name: str, output_dir: str | Path
) -> Path:
    output_path = Path(output_dir) / "actual_vs_predicted_best_model.png"
    plt.figure(figsize=(8, 6))
    plt.scatter(y_true, y_pred, alpha=0.7, color="#2a9d8f")
    min_value = min(float(np.min(y_true)), float(np.min(y_pred)))
    max_value = max(float(np.max(y_true)), float(np.max(y_pred)))
    plt.plot([min_value, max_value], [min_value, max_value], "r--", linewidth=2)
    plt.xlabel("Actual Delivery Time (min)")
    plt.ylabel("Predicted Delivery Time (min)")
    plt.title(f"Actual vs Predicted: {model_name}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_decision_tree_feature_importance(
    feature_names, importances, output_dir: str | Path
) -> Path:
    output_path = Path(output_dir) / "decision_tree_feature_importance.png"
    importance_df = (
        pd.DataFrame({"Feature": feature_names, "Importance": importances})
        .sort_values("Importance", ascending=False)
        .head(15)
    )
    plt.figure(figsize=(10, 7))
    sns.barplot(
        data=importance_df,
        x="Importance",
        y="Feature",
        hue="Feature",
        palette="mako",
        legend=False,
    )
    plt.title("Decision Tree Feature Importance")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path


def save_ann_loss_plot(history, output_dir: str | Path) -> Path:
    output_path = Path(output_dir) / "ann_training_loss.png"
    plt.figure(figsize=(8, 5))
    plt.plot(history.history["loss"], label="Training Loss", color="#264653")
    if "val_loss" in history.history:
        plt.plot(history.history["val_loss"], label="Validation Loss", color="#e76f51")
    plt.title("ANN Training Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
    return output_path
