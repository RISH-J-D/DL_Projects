import streamlit as st
import joblib

# Load model and vectorizer
model = joblib.load("model/news_model.pkl")
vectorizer = joblib.load("model/vectorizer.pkl")

st.title("📰 News Text Classification")

st.write("This application classifies news articles into categories.")

st.write("Categories:")
st.write("World | Sports | Business | SciTech")

# User input
user_input = st.text_area("Enter news text:")

if st.button("Predict Category"):

    if user_input.strip() == "":
        st.warning("Please enter some text.")
    else:

        text_vector = vectorizer.transform([user_input])

        prediction = model.predict(text_vector)

        st.success(f"Predicted Category: **{prediction[0]}**")