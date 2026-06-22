import streamlit as st
import joblib
import numpy as np



model = joblib.load(
    "disease_model.pkl"
)



st.title(
    "🩺 Disease Prediction System"
)



st.write(
    "Enter symptoms to predict disease"
)



fever = st.selectbox(
    "Fever",
    ["No","Yes"]
)


cough = st.selectbox(
    "Cough",
    ["No","Yes"]
)


headache = st.selectbox(
    "Headache",
    ["No","Yes"]
)


fatigue = st.selectbox(
    "Fatigue",
    ["No","Yes"]
)


bodypain = st.selectbox(
    "Body Pain",
    ["No","Yes"]
)




if st.button("Predict Disease"):


    input_data = np.array([

        1 if fever=="Yes" else 0,

        1 if cough=="Yes" else 0,

        1 if headache=="Yes" else 0,

        1 if fatigue=="Yes" else 0,

        1 if bodypain=="Yes" else 0

    ]).reshape(1,-1)



    prediction = model.predict(
        input_data
    )


    st.success(
        f"Predicted Disease: {prediction[0]}"
    )