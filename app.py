import streamlit as st
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    root_mean_squared_error
)

import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="California Housing Prediction",
    layout="wide"
)

st.title("California Housing Price Prediction")

df = pd.read_csv("cleaned_housing.csv")

X = df.drop("median_house_value", axis=1)

y = df["median_house_value"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

@st.cache_resource
def train_model():

    model = LinearRegression()

    model.fit(X_train, y_train)

    return model

model = train_model()

y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)

mae = mean_absolute_error(y_test, y_pred)

rmse = root_mean_squared_error(y_test, y_pred)

r2 = r2_score(y_test, y_pred)

st.subheader("Model Evaluation")

metric1, metric2, metric3, metric4 = st.columns(4)

metric1.metric("MSE", f"{mse:,.0f}")

metric2.metric("MAE", f"{mae:,.0f}")

metric3.metric("RMSE", f"{rmse:,.0f}")

metric4.metric("R² Score", f"{r2:.4f}")

graph1, graph2 = st.columns(2)

with graph1:

    st.subheader("Actual vs Predicted")

    fig1, ax1 = plt.subplots(figsize=(6,5))

    ax1.scatter(y_test, y_pred)

    ax1.set_xlabel("Actual Values")

    ax1.set_ylabel("Predicted Values")

    st.pyplot(fig1)

with graph2:

    st.subheader("Residual Distribution")

    residuals = y_test - y_pred

    fig2, ax2 = plt.subplots(figsize=(6,5))

    sns.histplot(residuals, kde=True, ax=ax2)

    st.pyplot(fig2)

st.subheader("Correlation Heatmap")

fig3, ax3 = plt.subplots(figsize=(12,8))

sns.heatmap(
    df.corr(),
    annot=True,
    cmap="coolwarm",
    ax=ax3
)

st.pyplot(fig3)

st.subheader("Predict House Price")

col1, col2 = st.columns(2)

with col1:

    longitude = st.slider(
        "Longitude",
        min_value=-124.0,
        max_value=-114.0,
        value=-122.23
    )

    latitude = st.slider(
        "Latitude",
        min_value=32.0,
        max_value=42.0,
        value=37.88
    )

    housing_median_age = st.slider(
        "Housing Median Age",
        min_value=1,
        max_value=52,
        value=41
    )

    total_rooms = st.slider(
        "Total Rooms",
        min_value=1,
        max_value=10000,
        value=880
    )

with col2:

    total_bedrooms = st.slider(
        "Total Bedrooms",
        min_value=1,
        max_value=5000,
        value=129
    )

    population = st.slider(
        "Population",
        min_value=1,
        max_value=10000,
        value=322
    )

    households = st.slider(
        "Households",
        min_value=1,
        max_value=5000,
        value=126
    )

    median_income = st.slider(
        "Median Income",
        min_value=0.0,
        max_value=15.0,
        value=8.3
    )

ocean = st.selectbox(
    "Ocean Proximity",
    [
        "<1H OCEAN",
        "INLAND",
        "ISLAND",
        "NEAR BAY",
        "NEAR OCEAN"
    ]
)

rooms_per_household = total_rooms / households

bedrooms_per_room = total_bedrooms / total_rooms

population_per_household = population / households

ocean_proximity_1H_OCEAN = 0
ocean_proximity_INLAND = 0
ocean_proximity_ISLAND = 0
ocean_proximity_NEAR_BAY = 0
ocean_proximity_NEAR_OCEAN = 0

if ocean == "<1H OCEAN":
    ocean_proximity_1H_OCEAN = 1

elif ocean == "INLAND":
    ocean_proximity_INLAND = 1

elif ocean == "ISLAND":
    ocean_proximity_ISLAND = 1

elif ocean == "NEAR BAY":
    ocean_proximity_NEAR_BAY = 1

elif ocean == "NEAR OCEAN":
    ocean_proximity_NEAR_OCEAN = 1

input_data = pd.DataFrame({

    "longitude": [longitude],

    "latitude": [latitude],

    "housing_median_age": [housing_median_age],

    "total_rooms": [total_rooms],

    "total_bedrooms": [total_bedrooms],

    "population": [population],

    "households": [households],

    "median_income": [median_income],

    "rooms_per_household": [rooms_per_household],

    "bedrooms_per_room": [bedrooms_per_room],

    "population_per_household": [population_per_household],

    "ocean_proximity_<1H OCEAN": [ocean_proximity_1H_OCEAN],

    "ocean_proximity_INLAND": [ocean_proximity_INLAND],

    "ocean_proximity_ISLAND": [ocean_proximity_ISLAND],

    "ocean_proximity_NEAR BAY": [ocean_proximity_NEAR_BAY],

    "ocean_proximity_NEAR OCEAN": [ocean_proximity_NEAR_OCEAN]

})

if st.button("Predict House Price"):

    prediction = model.predict(input_data)

    st.success(
        f"Predicted House Price: ${prediction[0]:,.2f}"
    )