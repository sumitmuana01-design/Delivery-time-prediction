# Delivery Time Prediction System Using Machine Learning

## Project Overview

This mini project predicts `delivery_time_min` for an order using historical delivery-related features. It is designed for a college machine learning syllabus and demonstrates the complete regression workflow: data generation or loading, preprocessing, feature engineering, model training, evaluation, model saving, and deployment with Streamlit.

## Features Used

- `delivery_distance_km`
- `weather`
- `traffic_level`
- `vehicle_type`
- `preparation_time_min`
- `courier_experience_yrs`
- `order_hour`
- `day_of_week`
- `is_peak_hour`

### Engineered Features

- `weekend_flag`
- `peak_hour_flag`
- `weather_risk`
- `traffic_risk`
- `vehicle_speed_score`
- `traffic_weather_risk_score`
- `distance_prep_interaction`
- `distance_peak_interaction`
- `experience_distance_ratio`

## Algorithms Used

- Linear Regression
- K-Nearest Neighbors Regressor
- Decision Tree Regressor
- Support Vector Regressor
- Artificial Neural Network using TensorFlow/Keras

## Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R2 Score

## Project Structure

```text
delivery-time-prediction/
├── app/
│   └── app.py
├── data/
├── models/
├── notebooks/
├── reports/
├── src/
│   ├── __init__.py
│   ├── data_generator.py
│   ├── evaluate.py
│   ├── feature_engineering.py
│   ├── predict.py
│   ├── preprocess.py
│   └── train.py
├── README.md
└── requirements.txt
```

## Dataset

If no dataset is available, the project automatically generates a realistic synthetic CSV dataset with more than 1000 rows in `data/delivery_data.csv`.

The synthetic data follows practical delivery relationships:

- larger distance usually increases delivery time
- heavy traffic increases delays
- rainy and stormy weather increase travel time
- bikes can be faster than cars in heavy traffic for short urban distances
- preparation time adds to total time
- peak hour causes additional delay

## How to Install Dependencies

```bash
pip install -r requirements.txt
```

### Python Version Note

TensorFlow support is typically available on Python `3.11` or `3.12`. If your machine uses a newer Python version such as `3.13` or `3.14`, the ANN code is still included in the project, but ANN training may require running the project in a TensorFlow-compatible Python environment.

## How to Train Models

Run the training pipeline from the project root:

```bash
python -m src.train
```

This will:

- generate the synthetic dataset if not already present
- preprocess and engineer features
- train all required regression models
- compare model performance
- save the best model in `models/`
- save EDA and evaluation visuals in `reports/`

## How to Run the Streamlit App

```bash
streamlit run app/app.py
```

## Output Files

After training, the project generates:

- trained model files in `models/`
- dataset CSV in `data/`
- charts and reports in `reports/`

## Current Best Model Result

On the generated synthetic dataset in this workspace, the best-performing trained model was:

- Model: `Linear Regression`
- RMSE: `5.01`
- R2 Score: `0.9042`

Note: In this current environment, TensorFlow ANN training was skipped because TensorFlow is not available for Python `3.14`. The ANN implementation is still included in the source code and can be trained in a compatible Python environment.

## Sample Input

- Delivery Distance: `6.5 km`
- Weather: `Rainy`
- Traffic Level: `High`
- Vehicle Type: `Bike`
- Preparation Time: `18 min`
- Courier Experience: `4 years`
- Order Hour: `20`
- Day of Week: `Friday`
- Peak Hour Flag: `1`

## Sample Output

- Predicted Delivery Time: approximately `55 to 75 minutes`
- Model Used: best-performing model selected during training

## Notes for Viva

- This is a supervised learning regression project because the target variable is continuous.
- Preprocessing includes missing value handling, duplicate removal, encoding, and scaling.
- Feature engineering improves predictive performance using domain-inspired delivery features.
- The final model is selected mainly using RMSE and R2 score.
- The Streamlit app demonstrates simple deployment for end users.
