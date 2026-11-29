import streamlit as st
import pandas as pd
import joblib

FEATURES = ['Pclass', 'Sex_encoded', 'Age', 'Fare']

@st.cache_resource
def load_model():
    return joblib.load('model.joblib')

st.title("Titanic Survival Predictor")
st.write("Enter details below to predict the likelihood of survival:")

pclass = st.selectbox("Ticket Class (Pclass)", [1, 2, 3], index=2, help="1 = 1st, 2 = 2nd, 3 = 3rd")
sex = st.radio("Sex", ["female", "male"], index=0)
age = st.slider("Age", 1, 100, 30)
fare = st.slider("Fare paid (in £)", 0, 500, 30)

if st.button("Predict"):
    try:
        model = load_model()
    except FileNotFoundError:
        st.error("The model file is missing. Please make sure model.joblib exists in the directory.")
        st.stop()

    # Prepare row mirroring the training features
    row = pd.DataFrame([[pclass, 1 if sex == 'female' else 0, age, fare]], columns=FEATURES)

    # Prediction
    prob = model.predict_proba(row)[0][1]
    prediction = model.predict(row)[0]

    st.subheader("Prediction Result:")
    if prediction == 1:
        st.success(f"Predicted to SURVIVE with {prob:.1%} probability.")
    else:
        st.error(f"Predicted to NOT SURVIVE with {1-prob:.1%} probability of non-survival.")

    st.metric("Estimated Survival Probability", f"{prob:.0%}")
    st.caption("Disclaimer: This is a learning exercise describing historical data and does not constitute advice.")
