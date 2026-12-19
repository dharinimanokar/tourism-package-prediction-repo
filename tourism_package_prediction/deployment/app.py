import os
import streamlit as st
import pandas as pd
import joblib

# Load the model committed by the pipeline (sits next to this file)
model_path = os.path.join(os.path.dirname(__file__), "best_tourism_model.joblib")

if os.path.exists(model_path):
    model = joblib.load(model_path)
else:
    st.warning("Model file not found. Place 'best_tourism_model.joblib' in the deployment directory.")
    model = None

st.title("Wellness Tourism Package Purchase Prediction")
st.write("""
This application predicts the likelihood of a customer purchasing the new Wellness Tourism Package
based on their profile and marketing engagement parameters.
""")

# Dynamic forms to capture input values matching the Tourism dataset
age = st.number_input("Age", 18.0, 100.0, 35.0, 1.0)
type_of_contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
city_tier = st.selectbox("City Tier", [1, 2, 3])
duration_of_pitch = st.number_input("Duration of Pitch (min)", 0.0, 120.0, 15.0, 1.0)
occupation = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
gender = st.selectbox("Gender", ["Male", "Female"])
num_person_visiting = st.number_input("Number of Persons Visiting", 1, 10, 2)
num_followups = st.number_input("Number of Follow-ups", 1, 10, 3)
product_pitched = st.selectbox("Product Pitched", ["Deluxe", "Basic", "Standard", "Super Deluxe", "King"])
pref_property_star = st.selectbox("Preferred Property Star", [3, 4, 5])
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
num_trips = st.number_input("Number of Trips", 1, 20, 3)
passport = st.selectbox("Has Passport?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
pitch_satisfaction = st.slider("Pitch Satisfaction Score", 1, 5, 3)
own_car = st.selectbox("Owns Car?", [0, 1], format_func=lambda x: "Yes" if x == 1 else "No")
num_children = st.number_input("Number of Children Visiting", 0, 5, 1)
designation = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
monthly_income = st.number_input("Monthly Income", 0.0, 100000.0, 22000.0, 100.0)

input_data = pd.DataFrame([{
    "Age": age,
    "TypeofContact": type_of_contact,
    "CityTier": city_tier,
    "DurationOfPitch": duration_of_pitch,
    "Occupation": occupation,
    "Gender": gender,
    "NumberOfPersonVisiting": num_person_visiting,
    "NumberOfFollowups": num_followups,
    "ProductPitched": product_pitched,
    "PreferredPropertyStar": pref_property_star,
    "MaritalStatus": marital_status,
    "NumberOfTrips": num_trips,
    "Passport": passport,
    "PitchSatisfactionScore": pitch_satisfaction,
    "OwnCar": own_car,
    "NumberOfChildrenVisiting": num_children,
    "Designation": designation,
    "MonthlyIncome": monthly_income
}])

if st.button("Predict Purchase Likelihood"):
    if model is not None:
        # Predicting likelihood using the calibrated classification threshold (0.45)
        proba = model.predict_proba(input_data)[0, 1]
        prediction = 1 if proba >= 0.45 else 0
        
        st.subheader("Prediction Results:")
        if prediction == 1:
            st.success(f"The customer is **highly likely** to purchase the package (Probability: {proba:.2%})")
        else:
            st.info(f"The customer is **unlikely** to purchase the package (Probability: {proba:.2%})")
    else:
        st.error("Model could not be loaded. Please check the logs.")
