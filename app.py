import streamlit as st
import pandas as pd
import joblib

# Load model
model = joblib.load("house_price_model.pkl")

st.title("🏡 House Price Prediction App")
st.write("Enter housing details to predict median house value (California dataset).")

# User inputs
MedInc = st.number_input("Median Income (10k $)", min_value=0.0, step=0.1)
HouseAge = st.number_input("House Age", min_value=1.0, step=1.0)
AveRooms = st.number_input("Average Rooms", min_value=0.0, step=0.1)
AveBedrms = st.number_input("Average Bedrooms", min_value=0.0, step=0.1)
Population = st.number_input("Population", min_value=0.0, step=1.0)
AveOccup = st.number_input("Average Occupancy", min_value=0.0, step=0.1)
Latitude = st.number_input("Latitude", min_value=32.0, max_value=42.0, step=0.1)
Longitude = st.number_input("Longitude", min_value=-124.0, max_value=-114.0, step=0.1)

if st.button("Predict"):
    features = [[MedInc, HouseAge, AveRooms, AveBedrms, Population, AveOccup, Latitude, Longitude]]
    prediction = model.predict(features)
    st.success(f"🏠 Predicted Median House Value: ${prediction[0]*100000:.2f}")
