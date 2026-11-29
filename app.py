"""Streamlit app: predicts whether a customer will buy the Wellness Tourism Package."""
import joblib
import pandas as pd
import streamlit as st

st.title("Wellness Tourism Package Predictor")

# Load the model once and cache it, so it is not reloaded on every interaction.
@st.cache_resource
def load_model():
    return joblib.load("models/best_model.joblib")

model = load_model()

# Two columns of inputs to keep the form compact.
c1, c2 = st.columns(2)
with c1:
    age = st.number_input("Age", 18, 100, 35)
    contact = st.selectbox("Type of Contact", ["Self Enquiry", "Company Invited"])
    tier = st.selectbox("City Tier", [1, 2, 3])
    occ = st.selectbox("Occupation", ["Salaried", "Small Business", "Large Business", "Free Lancer"])
    gender = st.selectbox("Gender", ["Male", "Female"])
    persons = st.number_input("Number of Persons Visiting", 1, 10, 3)
    star = st.selectbox("Preferred Property Star", [3.0, 4.0, 5.0])
    marital = st.selectbox("Marital Status", ["Single", "Married", "Divorced", "Unmarried"])
    trips = st.number_input("Number of Trips per Year", 0, 30, 3)
    passport = st.selectbox("Passport", [0, 1])
with c2:
    car = st.selectbox("Own Car", [0, 1])
    kids = st.number_input("Children Visiting (under 5)", 0, 5, 0)
    desig = st.selectbox("Designation", ["Executive", "Manager", "Senior Manager", "AVP", "VP"])
    income = st.number_input("Monthly Income", 1000, 200000, 25000)
    sat = st.slider("Pitch Satisfaction Score", 1, 5, 3)
    product = st.selectbox("Product Pitched", ["Basic", "Standard", "Deluxe", "Super Deluxe", "King"])
    follow = st.number_input("Number of Followups", 0, 10, 3)
    dur = st.number_input("Duration of Pitch (min)", 1, 150, 15)

# When the button is clicked, build the input DataFrame and predict.
if st.button("Predict"):
    # Save all inputs as one row with the same column names used in training.
    df = pd.DataFrame([{
        "Age": age, "TypeofContact": contact, "CityTier": tier, "DurationOfPitch": dur,
        "Occupation": occ, "Gender": gender, "NumberOfPersonVisiting": persons,
        "NumberOfFollowups": follow, "ProductPitched": product, "PreferredPropertyStar": star,
        "MaritalStatus": marital, "NumberOfTrips": trips, "Passport": passport,
        "PitchSatisfactionScore": sat, "OwnCar": car, "NumberOfChildrenVisiting": kids,
        "Designation": desig, "MonthlyIncome": income}])
    st.dataframe(df)

    # Probability of purchase (class 1) and a plain-language decision at a 50% threshold.
    p = model.predict_proba(df)[0, 1]
    st.metric("Purchase probability", f"{p:.1%}")
    if p >= 0.5:
        st.success("Likely to buy: prioritise this customer.")
    else:
        st.warning("Unlikely to buy: consider a lower-cost campaign.")
