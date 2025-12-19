import streamlit as st
import pickle
import pandas as pd

# ===============================
# Page Config
# ===============================
st.set_page_config(
    page_title="Car Price Prediction",
    page_icon="🚗",
    layout="centered"
)

# ===============================
# Load Model & Columns
# ===============================
model = pickle.load(open("car_price_model.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

# ===============================
# Title
# ===============================
st.markdown(
    "<h1 style='text-align: center;'>🚗 Car Selling Price Prediction</h1>",
    unsafe_allow_html=True
)

st.markdown("---")

# ===============================
# Input Layout
# ===============================
col1, col2 = st.columns(2)

with col1:
    year = st.number_input("📅 Car Year", 1990, 2025, 2015)
    km_driven = st.number_input("🛣️ KM Driven", 0, 500000, 50000)
    seats = st.number_input("💺 Seats", 2, 10, 5)

with col2:
    fuel = st.selectbox("⛽ Fuel Type", ["Petrol", "Diesel", "CNG"])
    transmission = st.selectbox("⚙️ Transmission", ["Manual", "Automatic"])
    seller_type = st.selectbox("🏷️ Seller Type", ["Individual", "Dealer"])
    owner = st.selectbox(
        "👤 Owner",
        ["First Owner", "Second Owner", "Third Owner"]
    )

# ===============================
# Prepare Input DataFrame
# ===============================
input_df = pd.DataFrame(columns=columns)
input_df.loc[0] = 0

# Numeric
if 'year' in input_df.columns:
    input_df.at[0, 'year'] = year

if 'km_driven' in input_df.columns:
    input_df.at[0, 'km_driven'] = km_driven

if 'seats' in input_df.columns:
    input_df.at[0, 'seats'] = seats

# Categorical (One Hot)
for col in input_df.columns:
    if fuel in col:
        input_df.at[0, col] = 1
    if transmission in col:
        input_df.at[0, col] = 1
    if seller_type in col:
        input_df.at[0, col] = 1
    if owner in col:
        input_df.at[0, col] = 1

# ===============================
# Prediction Button
# ===============================
st.markdown("---")

if st.button("🔮 Predict Selling Price"):
    prediction = model.predict(input_df)
    price = round(prediction[0], 2)

    st.success(f"💰 Estimated Car Price: {price:,} EGP")

    with st.expander("🔍 Show Input Data"):
        st.write(input_df)
