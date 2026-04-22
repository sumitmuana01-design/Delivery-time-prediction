import streamlit as st
from src.predict import predict_delivery_time

st.title("Delivery Time Prediction")

distance = st.number_input("Distance (km)", 0.5, 25.0, 5.0, 0.5)
weather = st.selectbox("Weather", ["Sunny", "Cloudy", "Rainy", "Stormy", "Foggy"])
traffic = st.selectbox("Traffic", ["Low", "Medium", "High"])
vehicle = st.selectbox("Vehicle", ["Bike", "Scooter", "Car"])
prep_time = st.number_input("Preparation Time (min)", 5, 60, 15)
experience = st.number_input("Courier Experience (years)", 0.0, 20.0, 4.0, 0.5)
order_hour = st.slider("Order Hour", 0, 23, 19)
day = st.selectbox(
    "Day of Week",
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
)
peak_hour = st.selectbox("Peak Hour", [0, 1])

if st.button("Predict"):
    try:
        result = predict_delivery_time(
            delivery_distance_km=distance,
            weather=weather,
            traffic_level=traffic,
            vehicle_type=vehicle,
            preparation_time_min=prep_time,
            courier_experience_yrs=experience,
            order_hour=order_hour,
            day_of_week=day,
            peak_hour_flag=peak_hour,
        )

        st.success(f"Predicted Delivery Time: {result['predicted_delivery_time_min']} minutes")
        st.write("Model Used:", result["model_used"])
        st.write(result["interpretation"])

    except Exception as e:
        st.error(f"Error: {e}")
