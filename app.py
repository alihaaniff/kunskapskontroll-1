import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

# läs in data
df = pd.read_csv("car_price_dataset.csv", sep=";")
df = df.dropna()

# gör om kategorisk data till siffror
df_encoded = pd.get_dummies(df, drop_first=True)

# dela upp i X och y
X = df_encoded.drop("Price", axis=1)
y = df_encoded["Price"]

# träna modell
model = LinearRegression()
model.fit(X, y)

st.title("Bilpris-app")
st.write("Fyll i information om bilen för att få ett uppskattat pris.")

# användarens val
brand = st.selectbox("Välj märke", sorted(df["Brand"].unique()))
model_name = st.selectbox("Välj modell", sorted(df["Model"].unique()))
year = st.number_input("Årsmodell", min_value=int(df["Year"].min()), max_value=int(df["Year"].max()))
engine_size = st.number_input("Motorstorlek", min_value=float(df["Engine_Size"].min()), max_value=float(df["Engine_Size"].max()))
fuel_type = st.selectbox("Bränsletyp", sorted(df["Fuel_Type"].unique()))
transmission = st.selectbox("Växellåda", sorted(df["Transmission"].unique()))
mileage = st.number_input("Miltal", min_value=int(df["Mileage"].min()), max_value=int(df["Mileage"].max()))
doors = st.number_input("Antal dörrar", min_value=int(df["Doors"].min()), max_value=int(df["Doors"].max()))
owner_count = st.number_input("Antal tidigare ägare", min_value=int(df["Owner_Count"].min()), max_value=int(df["Owner_Count"].max()))

# skapa en rad med användarens värden
input_data = pd.DataFrame([{"Year": year,
    "Engine_Size": engine_size,
    "Mileage": mileage,
    "Doors": doors,
    "Owner_Count": owner_count,
    "Brand": brand,
    "Model": model_name,
    "Fuel_Type": fuel_type,
    "Transmission": transmission}])

# gör om till samma format som träningsdatan
input_data = pd.get_dummies(input_data)
input_data = input_data.reindex(columns=X.columns, fill_value=0)

# prediktion
if st.button("Beräkna pris"):
    prediction = model.predict(input_data)[0]
    st.success(f"Uppskattat pris: {prediction:.0f}")