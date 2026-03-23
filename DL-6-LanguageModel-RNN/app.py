import streamlit as st
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

model = load_model("language_model.h5")
tokenizer = pickle.load(open("tokenizer.pkl","rb"))

max_seq_len = model.input_shape[1] + 1


def predict_words(text):

    token_list = tokenizer.texts_to_sequences([text])[0]

    token_list = pad_sequences(
        [token_list],
        maxlen=max_seq_len-1,
        padding='pre'
    )

    predicted = model.predict(token_list)[0]

    top_indices = predicted.argsort()[-5:][::-1]

    results = []

    for i in top_indices:
        results.append(tokenizer.index_word.get(i,""))

    return results


st.title("Optimized Language Model")

sentence = st.text_input("Enter a sentence")

if st.button("Predict"):

    if sentence:

        words = predict_words(sentence)

        st.write("Top Predictions:")

        for w in words:
            st.success(w)