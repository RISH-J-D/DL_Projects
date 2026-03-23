import streamlit as st
import numpy as np
import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Load model
model = load_model("model/text_model.h5")
tokenizer = pickle.load(open("model/tokenizer.pkl","rb"))

max_seq_len = 5

st.title("LSTM Text Generator")

seed_text = st.text_input("Enter starting text")

num_words = st.slider("Number of words to generate",1,20,5)

if st.button("Generate Text"):

    output = seed_text

    for _ in range(num_words):
        token_list = tokenizer.texts_to_sequences([output])[0]
        token_list = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')

        predicted = np.argmax(model.predict(token_list), axis=-1)

        for word, index in tokenizer.word_index.items():
            if index == predicted:
                output += " " + word
                break

    st.success(output)